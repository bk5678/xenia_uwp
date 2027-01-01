// Run the generated x64 code with and without the intermediate PPC write.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

#include "xenia/cpu/backend/x64/x64_draw_math.h"

using namespace xe::cpu::hir;
using Vectors = xe::cpu::backend::x64::draw_math::Vectors;
constexpr size_t kStart = offsetof(xe::cpu::ppc::PPCContext, v);
constexpr size_t Slot(unsigned id) { return kStart + (id % 128) * 16; }

struct Emitter : Xbyak::CodeGenerator {
  Emitter() : Xbyak::CodeGenerator(1024 * 1024) {}
  static constexpr int XMM_COUNT = 12;
  Xbyak::Reg64 GetContextReg() const {
#if defined(_WIN32)
    return rcx;
#else
    return rdi;
#endif
  }
  static void SetupReg(const Value* v, Xbyak::Xmm& reg) {
    reg = Xbyak::Xmm(4 + v->reg.index);
  }
};

struct Node {
  OpcodeInfo info{};
  Instr i{};
  Value value{};
  Value::Use use{};
  explicit Node(Opcode op, int reg = 0) {
    info.num = op;
    i.opcode = &info;
    i.dest = &value;
    value.reg.index = reg;
    value.type = VEC128_TYPE;
  }
  void Read(Node& next) {
    use.instr = &next.i;
    value.use_head = &use;
  }
};
struct Example {
  Node first{OPCODE_STORE_CONTEXT}, marker{OPCODE_SOURCE_OFFSET};
  Node a{OPCODE_LOAD_CONTEXT, 0}, b{OPCODE_LOAD_CONTEXT, 1};
  Node c{OPCODE_LOAD_CONTEXT, 2}, op, last{OPCODE_STORE_CONTEXT};
  Example(Opcode kind, unsigned slot, unsigned pos, bool marked, bool alias)
      : op(kind, alias ? 0 : 1) {
    const bool triple = kind == OPCODE_MUL_ADD;
    first.i.dest = last.i.dest = marker.i.dest = nullptr;
    first.i.src1.offset = last.i.src1.offset = Slot(slot);
    first.i.src2.value = &first.value;
    first.i.next = marked ? &marker.i : &a.i;
    marker.i.next = &a.i;
    a.i.next = &b.i;
    b.i.next = triple ? &c.i : &op.i;
    c.i.next = op.i.next = &last.i;
    if (triple) c.i.next = &op.i;
    a.i.src1.offset = Slot(slot + (pos == 0 ? 0 : 15));
    b.i.src1.offset = Slot(slot + (pos == 1 ? 0 : 27));
    c.i.src1.offset = Slot(slot + (pos == 2 ? 0 : 31));
    a.Read(op);
    b.Read(op);
    c.Read(op);
    op.i.src1.value = (slot & 1) ? &b.value : &a.value;
    op.i.src2.value = (slot & 1) ? &a.value : &b.value;
    if (triple) op.i.src3.value = &c.value;
    if (kind == OPCODE_VECTOR_ADD || kind == OPCODE_VECTOR_SUB) {
      op.i.flags = FLOAT32_TYPE;
    }
    last.i.src2.value = &op.value;
  }
};

// All rejected cases must leave the output cursor and the XMM tracker alone.
static void TestRejections() {
  Emitter e;
  Example x(OPCODE_MUL_ADD, 127, 1, true, false);
  Vectors v;
  const Instr* after = nullptr;
  auto reject = [&](bool reject_fma = false) {
    assert(!v.TryAccumulator(e, &x.first.i, &after,
      [=](bool three, const Instr*) { return !reject_fma || !three; }));
    assert(!after && !e.getSize());
  };
  reject(true);
  x.op.i.flags = 1;
  reject();
  x.op.i.flags = 0;
  x.first.i.backend_flags = 1;
  reject();
  x.first.i.backend_flags = 0;
  x.marker.info.num = OPCODE_CALL;
  reject();
  x.marker.info.num = OPCODE_SOURCE_OFFSET;
  ++x.last.i.src1.offset;
  reject();
  --x.last.i.src1.offset;
  ++x.a.i.src1.offset;
  reject();
  --x.a.i.src1.offset;
  x.b.i.src1.offset = Slot(0);
  reject();
  x.b.i.src1.offset = Slot(127);
  x.c.value.type = INT64_TYPE;
  reject();
  x.c.value.type = VEC128_TYPE;
  x.c.use.next = &x.a.use;
  reject();
  x.c.use.next = nullptr;
  x.b.i.backend_flags = 1;
  reject();
  x.b.i.backend_flags = 0;
  x.last.i.src2.value = &x.a.value;
  reject();
  x.last.i.src2.value = &x.op.value;
  x.last.i.block = reinterpret_cast<Block*>(&x.last);
  reject();
  x.last.i.block = nullptr;
  assert(v.TryAccumulator(e, &x.first.i, &after,
      [&](bool three, const Instr* m) { return three && m == &x.marker.i; }));
  assert(after == &x.last.i);
}

static size_t Program(Emitter& e, bool fold) {
  size_t matches = 0;
  const auto arg = e.GetContextReg();
  for (auto kind : {OPCODE_ADD, OPCODE_VECTOR_ADD, OPCODE_SUB,
                    OPCODE_VECTOR_SUB, OPCODE_MUL, OPCODE_MUL_ADD}) {
    for (unsigned i = 0; i < 128; ++i) {
      for (unsigned pos = 0; pos < (kind == OPCODE_MUL_ADD ? 3u : 2u); ++pos) {
        for (unsigned variant = 0; variant < 4; ++variant) {
          const bool tagged = (variant & 1) != 0;
          const bool alias = (variant & 2) != 0;
          Example x(kind, i, pos, tagged, alias);
          if ((i & 7) == 3) {
            // The old value may be both a multiplier and the addend.
            x.a.i.src1.offset = x.b.i.src1.offset = Slot(i);
          }
          Vectors v;
          const Instr* after = nullptr;
          // The context slot contains an old, unrelated value. The current
          // accumulator lives in XMM4. XMM5 still contains the old slot.
          e.vmovaps(e.xmm4, e.ptr[arg + Slot(i + 43)]);
          e.vmovaps(e.xmm5, e.ptr[arg + Slot(i)]);
          Node old(OPCODE_LOAD_CONTEXT, 1);
          old.i.src1.offset = Slot(i);
          v.Track(&old.i, nullptr);
          if (fold) {
            unsigned callbacks = 0;
            assert(v.TryAccumulator(e, &x.first.i, &after,
                [&](bool three, const Instr* m) {
                  assert(three == (kind == OPCODE_MUL_ADD));
                  assert(m == (tagged ? &x.marker.i : nullptr));
                  ++callbacks;
                  return true;
                }));
            assert(callbacks == 1 && after == &x.last.i);
          } else {
            e.vmovaps(e.ptr[arg + Slot(i)], e.xmm4);
            v.Clear();
            assert(v.TryArithmetic(e, &x.a.i, &after, [](bool) { return true; }));
            assert(after == &x.last.i);
          }
          e.vmovaps(e.ptr[arg + Slot(i)], alias ? e.xmm4 : e.xmm5);
          // Preserve a running checksum so later tests can't mask a mismatch.
          e.vxorps(e.xmm2, e.xmm2, alias ? e.xmm4 : e.xmm5);
          ++matches;
        }
      }
    }
  }
  e.vmovaps(e.ptr[arg + Slot(0)], e.xmm2);
  e.vzeroupper();
  e.ret();
  e.readyRE();
  return matches;
}

int main() {
  TestRejections();
  Emitter old, now;
  old.vxorps(old.xmm2, old.xmm2, old.xmm2);
  now.vxorps(now.xmm2, now.xmm2, now.xmm2);
  const size_t sites = Program(now, true);
  assert(Program(old, false) == sites && now.getSize() < old.getSize());
  std::mt19937 rng(0x84);
  using Context = std::array<uint32_t, sizeof(xe::cpu::ppc::PPCContext) / 4>;
  using Fn = void (*)(void*);
  for (unsigned k = 0; k < 96; ++k) {
    alignas(64) Context a{}, b{};
    for (auto& v : a) {
      v = k & 1 ? uint32_t(rng()) : uint32_t(0x3f000000u | (rng() & 0x807fffffu));
    }
    b = a;
    old.getCode<Fn>()(a.data());
    now.getCode<Fn>()(b.data());
    assert(a == b);
  }
  printf("PASS %zu accumulator sites, 96 contexts, code bytes %zu to %zu\n",
         sites, old.getSize(), now.getSize());
}
