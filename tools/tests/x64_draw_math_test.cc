// Standalone x64 emitter checks. No guest executable required.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

#include "xenia/cpu/backend/x64/x64_draw_math.h"

namespace dm = xe::cpu::backend::x64::draw_math;
using namespace xe::cpu::hir;

struct Emitter : Xbyak::CodeGenerator {
  static constexpr int XMM_COUNT = 12;
  Xbyak::Reg64 GetContextReg() const { return rsi; }
  static void SetupReg(const Value* v, Xbyak::Xmm& reg) {
    reg = Xbyak::Xmm(v->reg.index + 4);
  }
  static void SetupReg(const Value* v, Xbyak::Reg32& reg) {
    reg = Xbyak::Reg32(v->reg.index);
  }
  static void SetupReg(const Value* v, Xbyak::Reg64& reg) {
    reg = Xbyak::Reg64(v->reg.index);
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
  void Connect(Node& next) {
    i.next = &next.i;
    use.instr = &next.i;
    value.use_head = &use;
    next.i.src1.value = &value;
  }
};

void TestArithmetic() {
  constexpr size_t base = offsetof(xe::cpu::ppc::PPCContext, v);
  // Include reverse operand order, destination overlap and every lane type
  // we accept. The compiler may reuse an input register for the result.
  for (auto code : {OPCODE_ADD, OPCODE_SUB, OPCODE_MUL, OPCODE_VECTOR_ADD,
                    OPCODE_VECTOR_SUB, OPCODE_MUL_ADD}) {
    for (unsigned reverse = 0; reverse != 2; ++reverse) {
      Emitter e;
      dm::Vectors cache;
      Node a(OPCODE_LOAD_CONTEXT, 0), b(OPCODE_LOAD_CONTEXT, 4);
      Node c(OPCODE_LOAD_CONTEXT, 11), op(code, 4);
      const bool triple = code == OPCODE_MUL_ADD;
      if (code == OPCODE_VECTOR_ADD || code == OPCODE_VECTOR_SUB) {
        op.i.flags = FLOAT32_TYPE;
      }
      a.i.src1.offset = base;
      b.i.src1.offset = base + 16;
      c.i.src1.offset = base + 127 * 16;
      a.Connect(op);
      b.Connect(op);
      if (triple) c.Connect(op);
      a.i.next = &b.i;
      if (triple) {
        b.i.next = &c.i;
        op.i.src3.value = &c.value;
      }
      op.i.src1.value = reverse ? &b.value : &a.value;
      op.i.src2.value = reverse ? &a.value : &b.value;
      const Instr* after = nullptr;
      auto valid = [triple](bool mul_add) {
        assert(mul_add == triple);
        return true;
      };
      auto reject = [&]() {
        assert(!cache.TryArithmetic(e, &a.i, &after, valid));
        assert(!after && !e.getSize());
      };
      b.i.backend_flags = 1;
      reject();
      b.i.backend_flags = 0;
      ++a.i.src1.offset;
      reject();
      --a.i.src1.offset;
      Value::Use extra{};
      a.use.next = &extra;
      reject();
      a.use.next = nullptr;
      op.value.reg.index = 12;
      reject();
      op.value.reg.index = 4;
      const auto flags = op.i.flags;
      op.i.flags = 0x100;
      reject();
      op.i.flags = flags;
      assert(!cache.TryArithmetic(e, &a.i, &after, [](bool) { return false; }));
      assert(!after && !e.getSize());
      assert(cache.TryArithmetic(e, &a.i, &after, valid));
      assert(!after && e.getSize());
    }
  }
}

int main() {
  TestArithmetic();
  Emitter e;
  dm::Vectors v;
  const Instr* after = nullptr;
  constexpr size_t base = offsetof(xe::cpu::ppc::PPCContext, v);
  for (int n = 0; n < 128; ++n) {
    Node store(OPCODE_STORE_CONTEXT), load(OPCODE_LOAD_CONTEXT, 1);
    store.i.dest = nullptr;
    store.i.src2.value = &store.value;
    store.i.src1.offset = load.i.src1.offset = base + 16 * n;
    v.Clear();
    assert(!v.TryEmit(e, &load.i, &after));
    v.Track(&store.i, nullptr);
    assert(v.TryEmit(e, &load.i, &after) && !after);
    Node call(OPCODE_CALL);
    v.Track(&call.i, nullptr);
    assert(!v.TryEmit(e, &load.i, &after));
    Node x(OPCODE_EXTRACT), splat(OPCODE_SPLAT, 1);
    x.value.type = INT32_TYPE;
    Value lane{};
    lane.set_constant(uint8_t(n % 4));
    x.i.src2.value = &lane;
    load.Connect(x);
    x.Connect(splat);
    assert(v.TryEmit(e, &load.i, &after) && !after);
    lane.set_constant(uint8_t(4));
    assert(!v.TryEmit(e, &load.i, &after));
    lane.set_constant(uint8_t(0));
    Value::Use extra{};
    x.use.next = &extra;
    assert(!v.TryEmit(e, &load.i, &after));
  }
  Node cmp(OPCODE_COMPARE_SGT), store(OPCODE_STORE_CONTEXT);
  Value lhs{}, rhs{};
  lhs.type = rhs.type = INT32_TYPE;
  lhs.reg.index = 1;
  rhs.reg.index = 2;
  cmp.value.type = INT8_TYPE;
  cmp.i.src1.value = &lhs;
  cmp.i.src2.value = &rhs;
  cmp.Connect(store);
  store.i.dest = nullptr;
  store.i.src1.offset = offsetof(xe::cpu::ppc::PPCContext, cr0) + 7;
  store.i.src2.value = &cmp.value;
  assert(dm::TryStoreConditions(e, &cmp.i, &after) && !after);
  Value::Use another{};
  cmp.use.next = &another;
  assert(!dm::TryStoreConditions(e, &cmp.i, &after));
  assert(e.getSize() > 0);
  std::puts("PASS VMX arithmetic, vector registers, invalidation, splat lanes and CR uses");
}
