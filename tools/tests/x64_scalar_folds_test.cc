// Standalone C++20 x64 emitter checks. No guest executable required.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <deque>
#include <functional>

#include "xenia/cpu/backend/x64/x64_scalar_folds.h"

using namespace xe::cpu::hir;
namespace sf = xe::cpu::backend::x64::scalar_folds;

struct Emitter : Xbyak::CodeGenerator {
  static constexpr int XMM_COUNT = 12;
  static constexpr int GPR_COUNT = 6;
  using Callback = std::function<void(Emitter&, Xbyak::Label&)>;
  std::deque<Xbyak::Label> labels;
  std::deque<std::pair<Callback, Xbyak::Label>> tails;
  Xbyak::Reg64 GetContextReg() const { return rsi; }
  static void SetupReg(const Value* v, Xbyak::Reg64& r) {
    assert(uint32_t(v->reg.index) < GPR_COUNT);
    r = Xbyak::Reg64(8 + v->reg.index);
  }
  static void SetupReg(const Value* v, Xbyak::Xmm& r) {
    assert(uint32_t(v->reg.index) < XMM_COUNT);
    r = Xbyak::Xmm(v->reg.index + 4);
  }
  Xbyak::Label& NewCachedLabel() {
    labels.emplace_back();
    return labels.back();
  }
  Xbyak::Label& AddToTail(Callback callback) {
    tails.emplace_back(callback, Xbyak::Label());
    return tails.back().second;
  }
  void Finish() {
    ret();
    for (auto& [fn, label] : tails) fn(*this, label);
    ready();
  }
};

struct Node {
  OpcodeInfo info{};
  Instr i{};
  Value v{};
  Value::Use use{};
  Node(Opcode n, TypeName t, int idx = 0) {
    info.num = n;
    i.opcode = &info;
    v.type = t;
    v.reg.index = idx;
    i.dest = &v;
  }
  void Link(Node& next) {
    i.next = &next.i;
    use.instr = &next.i;
    v.use_head = &use;
    next.i.src1.value = &v;
  }
};

void CheckNarrow() {
  constexpr size_t base = offsetof(xe::cpu::ppc::PPCContext, r);
  Emitter e;
  const Instr* after = nullptr;
  for (unsigned slot = 0; slot < 32; ++slot) {
    for (auto narrow : {INT8_TYPE, INT16_TYPE, INT32_TYPE}) {
      for (auto op : {OPCODE_SIGN_EXTEND, OPCODE_ZERO_EXTEND}) {
        Node load(OPCODE_LOAD_CONTEXT, INT64_TYPE);
        Node trunc(OPCODE_TRUNCATE, narrow);
        Node wide(op, INT64_TYPE, slot % 6);
        load.i.src1.offset = base + 8 * slot;
        load.Link(trunc);
        trunc.Link(wide);
        const auto start = e.getSize();
        assert(sf::TryInteger(e, &load.i, &after));
        assert(!after && e.getSize() > start);
        assert(sf::TryInteger(e, &trunc.i, &after) && !after);
      }
    }
  }
  Node load(OPCODE_LOAD_CONTEXT, INT64_TYPE);
  Node trunc(OPCODE_TRUNCATE, INT16_TYPE);
  Node wide(OPCODE_ZERO_EXTEND, INT64_TYPE);
  load.Link(trunc);
  trunc.Link(wide);
  const auto start = e.getSize();
  for (auto offset : {base + 1, base + 4, base + 256}) {
    load.i.src1.offset = offset;
    assert(!sf::TryInteger(e, &load.i, &after));
  }
  load.i.src1.offset = base;
  load.use.next = &wide.use;
  assert(!sf::TryInteger(e, &load.i, &after));
  load.use.next = nullptr;
  trunc.i.backend_flags = 1;
  assert(!sf::TryInteger(e, &load.i, &after));
  trunc.i.backend_flags = 0;
  wide.v.reg.index = Emitter::GPR_COUNT;
  assert(!sf::TryInteger(e, &trunc.i, &after));
  wide.v.reg.index = 0;
  wide.i.flags = 1;
  assert(!sf::TryInteger(e, &trunc.i, &after));
  wide.i.flags = 0;
  load.v.flags = VALUE_IS_CONSTANT;
  assert(!sf::TryInteger(e, &trunc.i, &after));
  load.v.flags = 0;
  load.info.num = OPCODE_LOAD;
  assert(!sf::TryInteger(e, &load.i, &after));
  assert(e.getSize() == start);
  // Multiple uses of the narrowed result may not discard the truncation.
  load.info.num = OPCODE_LOAD_CONTEXT;
  trunc.use.next = &wide.use;
  assert(sf::TryInteger(e, &load.i, &after) && after == &wide.i);
  e.Finish();
}

void CheckFloat() {
  Emitter e;
  int prepared = 0;
  auto prepare = [&] { ++prepared; };
  for (bool expand : {true, false}) {
    Node a(OPCODE_LOAD_CONTEXT, expand ? FLOAT32_TYPE : FLOAT64_TYPE);
    Node b(OPCODE_CONVERT, expand ? FLOAT64_TYPE : FLOAT32_TYPE);
    a.Link(b);
    assert(sf::TryFloat(e, &b.i, prepare));
    b.v.reg.index = 11;
    b.i.flags = ROUND_DYNAMIC;
    assert(sf::TryFloat(e, &b.i, prepare));
    const auto start = e.getSize();
    b.v.reg.index = Emitter::XMM_COUNT;
    assert(!sf::TryFloat(e, &b.i, prepare));
    b.v.reg.index = 1;
    a.v.flags = VALUE_IS_CONSTANT;
    assert(!sf::TryFloat(e, &b.i, prepare));
    a.v.flags = 0;
    b.i.backend_flags = 1;
    assert(!sf::TryFloat(e, &b.i, prepare));
    b.i.backend_flags = 0;
    a.v.type = INT64_TYPE;
    assert(!sf::TryFloat(e, &b.i, prepare));
    assert(e.getSize() == start);
  }
  assert(prepared == 4 && e.tails.size() == 4);
  e.Finish();
}

void CheckMaskedShifts() {
  uint64_t rng = 0xBC1A03E81ULL;
  unsigned total = 0;
  for (bool left : {false, true}) {
    for (unsigned shift = 0; shift < 64; ++shift) {
      for (unsigned variant = 0; variant < 10; ++variant) {
        const auto cut = shift & 31u;
        const uint32_t live = left ? UINT32_MAX << cut : UINT32_MAX >> cut;
        uint64_t keep = variant == 0 ? UINT64_MAX : variant == 1 ? UINT32_MAX
            : variant == 2 ? 0 : variant == 3 ? ~uint64_t(UINT32_MAX)
            : variant == 4 ? 0x13579BDFu : variant < 7 ? live
            : uint32_t(rng) & live;
        Node src(OPCODE_LOAD_CONTEXT, INT64_TYPE, 0);
        Node count(OPCODE_LOAD_CONTEXT, INT8_TYPE);
        Node mask(OPCODE_LOAD_CONTEXT, INT64_TYPE);
        Node op(left ? OPCODE_SHL : OPCODE_SHR, INT64_TYPE, 1);
        Node limit(OPCODE_AND, INT64_TYPE, variant & 1);
        count.v.set_constant(int8_t(shift));
        mask.v.set_constant(int64_t(keep));
        op.i.src1.value = &src.v;
        op.i.src2.value = &count.v;
        op.Link(limit);
        limit.i.src2.value = &mask.v;
        const Instr* after = nullptr;
        Emitter e;
        op.i.flags = 1;
        assert(!sf::TryMaskedShift(e, &op.i, &after));
        op.i.flags = 0;
        op.use.next = &op.use;
        assert(!sf::TryMaskedShift(e, &op.i, &after));
        op.use.next = nullptr;
        assert(e.getSize() == 0);
#if defined(_WIN32)
        e.mov(e.r8, e.rcx);
#else
        e.mov(e.r8, e.rdi);
#endif
        const bool ok = sf::TryMaskedShift(e, &op.i, &after);
        assert(ok == (shift && shift < 32 && keep <= UINT32_MAX &&
                      (left || !(keep & ~live))));
        if (!ok) continue;
        assert(!after);
        e.mov(e.rax, variant & 1 ? e.r9 : e.r8);
        e.Finish();
        auto run = e.getCode<uint64_t (*)(uint64_t)>();
        for (unsigned j = 0; j < 4096; ++j) {
          rng = rng * 6364136223846793005ULL + 1;
          const uint64_t x = j < 64 ? uint64_t(1) << j : rng;
          const uint64_t expect = (left ? x << shift : x >> shift) & keep;
          assert(run(x) == expect);
          ++total;
        }
      }
    }
  }
  std::printf("Checked %u masked shifts\n", total);
}

void CheckRotates() {
  uint64_t random = 0x405040020810LL;
  unsigned checked = 0;
  for (bool constant : {false, true}) {
    for (unsigned count = 0; count < 64; ++count) {
      for (uint32_t mask : {0u, 1u, 0x80000000u, 0x422301FFu, UINT32_MAX}) {
        for (int alias : {0, 1, 2}) {
          Node input(OPCODE_LOAD_CONTEXT, INT64_TYPE, 0);
          Node narrow(OPCODE_TRUNCATE, INT32_TYPE);
          Node amount(OPCODE_LOAD_CONTEXT, INT8_TYPE, 1);
          Node rot(OPCODE_ROTATE_LEFT, INT32_TYPE);
          Node keep(OPCODE_AND, INT32_TYPE);
          Node bits(OPCODE_LOAD_CONTEXT, INT32_TYPE);
          Node extend(OPCODE_ZERO_EXTEND, INT64_TYPE, alias);
          input.Link(narrow);
          narrow.Link(rot);
          rot.i.src2.value = &amount.v;
          if (constant) amount.v.set_constant(uint8_t(count));
          if (mask == UINT32_MAX) {
            rot.Link(extend);
          } else {
            rot.Link(keep);
            bits.v.set_constant(mask);
            keep.i.src2.value = &bits.v;
            keep.Link(extend);
          }
          Emitter e;
#if defined(_WIN32)
          e.mov(e.r8, e.rcx);
          e.mov(e.r9, e.rdx);
#else
          e.mov(e.r8, e.rdi);
          e.mov(e.r9, e.rsi);
#endif
          const Instr* after = &input.i;
          const auto start = e.getSize();
          Value::Use extra{};
          rot.use.next = &extra;
          assert(!sf::TryRotateWord(e, &narrow.i, &after));
          rot.use.next = nullptr;
          extend.i.backend_flags = 1;
          assert(!sf::TryRotateWord(e, &narrow.i, &after));
          extend.i.backend_flags = 0;
          assert(e.getSize() == start);
          assert(sf::TryRotateWord(e, &narrow.i, &after));
          assert(!after);
          e.mov(e.rax, Xbyak::Reg64(8 + alias));
          e.Finish();
          auto fn = e.getCode<uint64_t (*)(uint64_t, uint64_t)>();
          for (int trial = 0; trial < 512; ++trial) {
            random = random * 0x123456432109e63ULL + 318521;
            const unsigned shift = count & 31;
            const uint32_t word = uint32_t(random);
            const uint32_t result =
                (word << shift) | (word >> ((32 - shift) & 31));
            const uint64_t value = fn(random, uint64_t(count) | (random << 8));
            assert(value == (result & mask));
            ++checked;
          }
        }
      }
    }
  }
  std::printf("Checked %u word rotates\n", checked);
}

void CheckRoundedSource() {
  Node in(OPCODE_TO_SINGLE, FLOAT64_TYPE);
  Node cvt(OPCODE_CONVERT, FLOAT32_TYPE);
  in.Link(cvt);
  in.v.def = &in.i;
  Emitter e;
  assert(sf::TryFloat(e, &cvt.i, [] {}, true));
  assert(e.tails.empty());
  assert(sf::TryFloat(e, &cvt.i, [] {}, false));
  assert(e.tails.size() == 1);
  in.i.backend_flags = 1;
  assert(sf::TryFloat(e, &cvt.i, [] {}, true));
  assert(e.tails.size() == 2);
  e.Finish();
}

int main() {
  CheckRotates();
  CheckRoundedSource();
  CheckMaskedShifts();
  CheckNarrow();
  CheckFloat();
  std::puts("PASS narrow context reads, register extensions and conversion guards");
}
