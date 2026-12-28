// x86-64 standalone test. Exercise generated code, including unaligned data,
// source preservation, register aliasing, byte swaps and sign extension.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "third_party/xbyak/xbyak/xbyak_util.h"
#include "xenia/cpu/backend/x64/x64_word_access.h"

namespace {
using namespace xe::cpu::hir;
namespace wa = xe::cpu::backend::x64::word_access;

struct Node {
  OpcodeInfo op{};
  Instr i{};
  Value v{};
  Value::Use use{};
  Node(Opcode code, TypeName type, int idx = 0) {
    op.num = code;
    i.opcode = &op;
    i.dest = &v;
    v.type = type;
    v.reg.index = idx;
  }
  void Link(Node& consumer) {
    i.next = &consumer.i;
    use.instr = &consumer.i;
    v.use_head = &use;
    consumer.i.src1.value = &v;
  }
};

struct Emitter : Xbyak::CodeGenerator {
  Xbyak::Reg64 GetContextReg() const { return r11; }
  static void SetupReg(const Value* v, Xbyak::Reg64& r) {
    r = Xbyak::Reg64(8 + v->reg.index);
  }
  using Fn = uint64_t (*)(uint8_t*, uint64_t);
  Fn Compile(const wa::Access& a, bool movbe, bool alias) {
#if defined(_WIN32)
    mov(r10, rcx);
    mov(r8, rdx);
#else
    mov(r10, rdi);
    mov(r8, rsi);
#endif
    // Alias a load destination with the original address. Use a separate
    // address for stores, as their source must remain unchanged.
    if (alias && !a.store) mov(r8, r10);
    wa::Emit(*this, a, alias && !a.store ? r8 + 1 : r10 + 1, movbe);
    mov(rax, r8);
    ret();
    ready();
    return getCode<Fn>();
  }
};

unsigned Exercise(TypeName width, bool store, bool sign, unsigned swap,
                  bool offset, bool movbe, bool alias) {
  Node value(OPCODE_LOAD_CONTEXT, INT64_TYPE);
  Node base(OPCODE_LOAD_CONTEXT, INT64_TYPE, 1);
  Node displacement(OPCODE_LOAD_CONTEXT, INT64_TYPE);
  displacement.v.set_constant(int64_t(-12));
  Node first(store ? OPCODE_TRUNCATE
                   : offset ? OPCODE_LOAD_OFFSET : OPCODE_LOAD, width);
  Node change(OPCODE_BYTE_SWAP, width);
  Node tail(store ? (offset ? OPCODE_STORE_OFFSET : OPCODE_STORE)
                  : (sign ? OPCODE_SIGN_EXTEND : OPCODE_ZERO_EXTEND),
            INT64_TYPE);
  Node* head = &first;
  if (swap == 2) {
    head->Link(change);
    head = &change;
  }
  head->Link(tail);
  if (store) {
    first.i.src1.value = &value.v;
    tail.i.dest = nullptr;
    if (offset) {
      tail.i.src3.value = &head->v;
    } else {
      tail.i.src2.value = &head->v;
    }
  }
  auto& mem = store ? tail.i : first.i;
  mem.src1.value = &base.v;
  if (offset) mem.src2.value = &displacement.v;
  if (swap == 1) mem.flags = LOAD_STORE_BYTE_SWAP;
  wa::Access a;
  assert(wa::Match(&first.i, a, 7));
  assert(a.value == (store ? &value.v : &tail.v));
  assert(a.memory == &mem && a.sign == sign && a.width == width);
  assert(a.store == store && a.swap == bool(swap));
  assert(a.end == &tail.i);
  Emitter emitter;
  auto run = emitter.Compile(a, movbe, alias);
  const unsigned n = width == INT8_TYPE ? 1 : width == INT16_TYPE ? 2 : 4;
  std::mt19937_64 gen(492 + n * 101 + 17 * unsigned(store));
  for (uint32_t i = 0; i < 40000; ++i) {
    std::array<uint8_t, 24> data;
    for (auto& b : data) b = uint8_t(gen());
    const unsigned pos = 1 + (i & 7);
    auto want = data;
    uint64_t input = gen();
    uint64_t read = 0;
    for (unsigned j = 0; j < n; ++j) {
      unsigned index = pos + (swap ? n - 1 - j : j);
      if (store) want[index] = uint8_t(input >> (8 * j));
      read |= uint64_t(data[index]) << (8 * j);
    }
    if (sign && (read & (UINT64_C(1) << (8 * n - 1)))) {
      read |= UINT64_MAX << (8 * n);
    }
    assert(run(data.data() + pos - 1, input) == (store ? input : read));
    assert(data == want);
  }
  // Reject every case that can leave a consumed intermediate live.
  head->use.next = &head->use;
  assert(!wa::Match(&first.i, a, 7));
  head->use.next = nullptr;
  tail.i.backend_flags = 1;
  assert(!wa::Match(&first.i, a, 7));
  tail.i.backend_flags = 0;
  mem.flags = 0xFF;
  assert(!wa::Match(&first.i, a, 7));
  mem.flags = 0;
  if (offset) {
    mem.src2.value = &base.v;
    assert(!wa::Match(&first.i, a, 7));
  }
  return 40000;
}
unsigned Addresses() {
  std::mt19937_64 random(562132);
  unsigned checks = 0;
  for (int alias : {0, 1, 2}) {
    for (int64_t disp : {-INT64_C(65537), -INT64_C(1), INT64_C(0),
                         INT64_C(4), INT64_C(4096), INT64_C(0x80000000),
                         INT64_C(0x100000007)}) {
      for (bool indexed : {false, true}) {
        // Alternate addition and subtraction for constant displacements.
        const bool subtract = !indexed && alias == 2;
        Node lhs(OPCODE_LOAD_CONTEXT, INT64_TYPE, 0);
        Node rhs(OPCODE_LOAD_CONTEXT, INT64_TYPE, 1);
        Node add(subtract ? OPCODE_SUB : OPCODE_ADD, INT64_TYPE, alias);
        Node read(OPCODE_LOAD, INT32_TYPE, 2);
        add.i.src1.value = &lhs.v;
        add.i.src2.value = &rhs.v;
        if (!indexed) rhs.v.set_constant(disp);
        add.Link(read);
        assert(wa::AddressUse(&add.i, 7) == &read.i);
        add.use.next = &add.use;
        assert(!wa::AddressUse(&add.i, 7));
        add.use.next = nullptr;
        add.i.flags = 1;
        assert(!wa::AddressUse(&add.i, 7));
        add.i.flags = 0;
        Node mid(OPCODE_SOURCE_OFFSET, INT64_TYPE);
        add.i.next = &mid.i;
        mid.i.next = &read.i;
        assert(!wa::AddressUse(&add.i, 7));
        mid.op.num = OPCODE_CAST;
        assert(wa::AddressUse(&add.i, 7) == &read.i);
        if (indexed) {
          add.op.num = OPCODE_SUB;
          assert(!wa::AddressUse(&add.i, 7));
          add.op.num = OPCODE_ADD;
        }
        Emitter e;
#if defined(_WIN32)
        e.mov(e.r8, e.rcx);
        e.mov(e.r9, e.rdx);
#else
        e.mov(e.r8, e.rdi);
        e.mov(e.r9, e.rsi);
#endif
        wa::EmitAddress(e, &add.i);
        Xbyak::Reg64 result;
        e.SetupReg(&add.v, result);
        e.mov(e.rax, result);
        e.ret();
        e.ready();
        auto fn = e.getCode<uint64_t (*)(uint64_t, uint64_t)>();
        for (unsigned i = 0; i < 32768; ++i) {
          const uint64_t x = random(), y = random();
          const uint64_t off = indexed ? y : uint64_t(disp);
          const uint32_t expected = uint32_t(subtract ? x - off : x + off);
          assert(fn(x, y) == expected);
          ++checks;
        }
      }
    }
  }
  return checks;
}
unsigned ContextStores(bool movbe) {
  std::mt19937_64 rng(232034);
  unsigned checked = 0;
  for (auto w : {INT8_TYPE, INT16_TYPE, INT32_TYPE}) {
    for (bool swap : {false, true}) {
      if (w == INT8_TYPE && swap) continue;
      for (unsigned slot = 0; slot < 32; ++slot) {
        Node base(OPCODE_LOAD_CONTEXT, INT64_TYPE, 1);
        Node read(OPCODE_LOAD_CONTEXT, INT64_TYPE);
        Node narrow(OPCODE_TRUNCATE, w);
        Node store(OPCODE_STORE, INT32_TYPE);
        read.Link(narrow);
        narrow.Link(store);
        store.i.src1.value = &base.v;
        store.i.src2.value = &narrow.v;
        store.i.dest = nullptr;
        store.i.flags = swap ? LOAD_STORE_BYTE_SWAP : 0;
        constexpr size_t regs = offsetof(xe::cpu::ppc::PPCContext, r);
        wa::Access access;
        read.i.src1.offset = regs + 256;
        assert(!wa::Match(&read.i, access, 7));
        read.i.src1.offset = regs + 8 * slot + 1;
        assert(!wa::Match(&read.i, access, 7));
        read.i.src1.offset = regs + 8 * slot;
        Value::Use second{};
        read.use.next = &second;
        assert(!wa::Match(&read.i, access, 7));
        read.use.next = nullptr;
        assert(wa::Match(&read.i, access, 7));
        assert(access.context == &read.i && access.end == &store.i);
        Emitter e;
#if defined(_WIN32)
        e.mov(e.r10, e.rcx);
        e.mov(e.r11, e.rdx);
#else
        e.mov(e.r10, e.rdi);
        e.mov(e.r11, e.rsi);
#endif
        wa::Emit(e, access, e.r10 + 1, movbe);
        e.ret();
        e.ready();
        auto fn = e.getCode<void (*)(void*, void*)>();
        std::array<uint8_t, regs + 256> ctx{};
        const unsigned n = w == INT8_TYPE ? 1 : w == INT16_TYPE ? 2 : 4;
        for (int j = 0; j < 2048; ++j) {
          uint64_t value = rng();
          std::memcpy(&ctx[regs + slot * 8], &value, 8);
          std::array<uint8_t, 10> data;
          data.fill(0xC6);
          auto expected = data;
          for (unsigned k = 0; k < n; ++k) {
            expected[1 + (swap ? n - 1 - k : k)] = uint8_t(value >> (8 * k));
          }
          fn(data.data(), ctx.data());
          assert(expected == data);
          ++checked;
        }
      }
    }
  }
  return checked;
}
}  // namespace
int main() {
  std::printf("Checked %u address sums\n", Addresses());
  Xbyak::util::Cpu cpu;
  const unsigned stores = ContextStores(false) +
      (cpu.has(Xbyak::util::Cpu::tMOVBE) ? ContextStores(true) : 0);
  std::printf("Checked %u contextual stores\n", stores);
  unsigned checks = 0;
  for (auto w : {INT8_TYPE, INT16_TYPE, INT32_TYPE}) {
    for (bool offset : {false, true}) {
      for (bool movbe : {false, true}) {
        if (movbe && !cpu.has(Xbyak::util::Cpu::tMOVBE)) continue;
        for (unsigned swap = 0; swap <= (w == INT8_TYPE ? 0u : 2u); ++swap) {
          checks += Exercise(w, true, false, swap, offset, movbe, false);
          for (bool sign : {false, true}) {
            for (bool alias : {false, true}) {
              checks += Exercise(w, false, sign, swap, offset, movbe, alias);
            }
          }
        }
      }
    }
  }
  std::printf("Checked %u guest accesses\n", checks);
}
