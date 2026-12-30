// Standalone regression test. Build with the project src, root and LLVM
// include directories, and C++20 enabled.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "xenia/cpu/backend/x64/x64_condition_branch.h"
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
using namespace xe::cpu::hir;
namespace cb = xe::cpu::backend::x64::condition_branch;
struct X : public Xbyak::CodeGenerator {
  unsigned mapped = 0;
  template <class Reg>
  void SetupReg(const Value* v, Reg& r) {
    r = Reg(v->reg.index);
  }
  Xbyak::Reg64 GetContextReg() const {
#ifdef _WIN32
    return r8;
#else
    return rdx;
#endif
  }
  void MarkSourceOffset(const Instr* i) {
    assert(i->src1.offset == 0x4242);
    mapped++;
  }
};
// Model the context stores and use lists left after register allocation.
struct Case {
  std::array<Value, 2> in{};
  Value outs[4]{};
  Value::Use uses[4][3]{};
  Instr ins[12]{};
  OpcodeInfo info[12]{};
  Label label{};
  size_t num = 0, n = 0, used[4]{}, which = 0;
  size_t stored[3]{}, pick[3]{};
  Opcode preds[4]{};
  Instr* put(Opcode op) {
    auto* i = &ins[num];
    i->opcode = &info[num];
    info[num].num = op;
    if (num) {
      ins[num - 1].next = i;
      i->prev = &ins[num - 1];
    }
    num++;
    return i;
  }
  void use(int j, Instr* instr) {
    auto* u = &uses[j][used[j]++];
    u->next = outs[j].use_head;
    u->instr = instr;
    if (u->next) {
      u->next->prev = u;
    }
    outs[j].use_head = u;
  }
  void init(int w, int test, bool inv, int immediate, int scheme, int src) {
    in[0].type = in[1].type = w == 32 ? INT32_TYPE : INT64_TYPE;
#ifdef _WIN32
    in[0].reg.index = Xbyak::Operand::RCX;
    in[1].reg.index = Xbyak::Operand::RDX;
#else
    in[0].reg.index = Xbyak::Operand::RDI;
    in[1].reg.index = Xbyak::Operand::RSI;
#endif
    const int32_t literals[] = {0,         0,    -1,    1,   INT32_MIN,
                                INT32_MAX, 5775, -6806, 128, -129};
    if (immediate) {
      if (w == 32) {
        in[1].set_constant(literals[immediate]);
      } else {
        in[1].set_constant(int64_t(literals[immediate]));
      }
    }
    label.id = 18;
    which = scheme % 3;
    n = scheme < 3 ? 1 : 3;
    if (n == 1) {
      which = 0;
    }
    for (size_t j = 0; j < n; j++) {
      preds[j] =
          j == which ? Opcode(OPCODE_COMPARE_EQ + test)
          : j == 0   ? (scheme & 1 ? OPCODE_COMPARE_SLT : OPCODE_COMPARE_ULT)
          : j == 1   ? (scheme & 1 ? OPCODE_COMPARE_SGT : OPCODE_COMPARE_UGT)
                     : OPCODE_COMPARE_EQ;
      auto* i = put(preds[j]);
      i->src1.value = &in[0];
      i->src2.value = &in[1];
      i->dest = &outs[j];
      outs[j].type = INT8_TYPE;
      outs[j].def = i;
      stored[j] = j != which || (scheme != 0 && scheme < 6);
      if (stored[j]) {
        auto* s = put(OPCODE_STORE_CONTEXT);
        pick[j] = size_t((scheme + test) % 8) * 4 + j;
        s->src1.offset = pick[j];
        s->src2.value = &outs[j];
        use(j, s);
      }
    }
    if (src) {
      put(OPCODE_SOURCE_OFFSET)->src1.offset = 0x4242;
      if (src == 2) put(OPCODE_CONTEXT_BARRIER);
    }
    auto* b = put(inv ? OPCODE_BRANCH_FALSE : OPCODE_BRANCH_TRUE);
    b->src1.value = &outs[which];
    b->src2.label = &label;
    use(which, b);
  }
};
static bool oracle(Opcode op, int w, uint64_t a, uint64_t b) {
  int64_t s = w == 32 ? (int32_t)a : (int64_t)a,
          t = w == 32 ? (int32_t)b : (int64_t)b;
  if (w == 32) {
    a = uint32_t(a);
    b = uint32_t(b);
  }
  switch (op) {
    case OPCODE_COMPARE_EQ:
      return a == b;
    case OPCODE_COMPARE_NE:
      return a != b;
    case OPCODE_COMPARE_SLT:
      return s < t;
    case OPCODE_COMPARE_SLE:
      return s <= t;
    case OPCODE_COMPARE_SGT:
      return s > t;
    case OPCODE_COMPARE_SGE:
      return s >= t;
    case OPCODE_COMPARE_ULT:
      return a < b;
    case OPCODE_COMPARE_ULE:
      return a <= b;
    case OPCODE_COMPARE_UGT:
      return a > b;
    case OPCODE_COMPARE_UGE:
      return a >= b;
    default:
      abort();
  }
}
using Fn = int (*)(uint64_t, uint64_t, uint8_t*);
static int reject() {
  int done = 0;
  for (int k = 0; k < 28; k++) {
    Case c;
    c.init(64, 2, false, 0, 3, k >= 21 ? 2 : 1);
    auto& i = c.ins;
    switch (k) {
      case 0:
        c.in[0].type = FLOAT64_TYPE;
        c.in[1].type = FLOAT64_TYPE;
        break;
      case 1:
        c.in[1].type = INT32_TYPE;
        break;
      case 2:
        c.in[1].set_constant(int64_t(1) << 34);
        break;
      case 3:
        c.in[0].set_constant(int64_t(12));
        break;
      case 4:
        i[1].src1.offset = 32;
        break;
      case 5:
        c.info[2].num = OPCODE_ADD;
        break;
      case 6:
        c.info[1].num = OPCODE_STORE_LOCAL;
        break;
      case 7:
        c.info[6].num = OPCODE_TRAP;
        break;
      case 8:
        i[2].backend_flags = 1;
        break;
      case 9:
        i[6].backend_flags = 1;
        break;
      case 10:
        i[7].backend_flags = 1;
        break;
      case 11:
        i[5].flags = 1;
        break;
      case 12:
        c.use(1, &i[8]);
        break;
      case 13:
        i[7].src1.value = &c.outs[2];
        break;
      case 14:
        i[3].src2.value = &c.outs[2];
        break;
      case 15:
        i[2].src1.value = &c.in[1];
        break;
      case 16:
        i[2].block = reinterpret_cast<Block*>(uintptr_t(32));
        break;
      case 17:
        c.info[7].num = OPCODE_BRANCH;
        break;
      case 18:
        c.info[6].num = OPCODE_CONTEXT_BARRIER;
        break;
      case 19:
        c.outs[0].type = INT32_TYPE;
        break;
      case 20:
        i[7].src2.label = nullptr;
        break;
      case 21:
        i[7].backend_flags = 1;
        break;
      case 22:
        i[7].flags = 1;
        break;
      case 23:
        i[7].block = reinterpret_cast<Block*>(uintptr_t(32));
        break;
      case 24:
        c.info[7].num = OPCODE_ADD;
        break;
      case 25:
        i[7].dest = &c.outs[3];
        break;
      case 26:
        c.info[8].num = OPCODE_CALL_TRUE;
        break;
      case 27:
        i[6].flags = 1;
        break;
    }
    X e;
    const Instr* after = &c.ins[0];
    assert(!cb::TryEmit(e, i, &after));
    assert(e.getSize() == 0 && after == i);
    done++;
  }
  return done;
}
// Execute the actual generated bytes with the platform calling convention.
int main() {
  auto rejected = reject();
  std::mt19937_64 rng(3117753);
  uint64_t special[] = {0,
                        1,
                        2,
                        127,
                        128,
                        255,
                        256,
                        32767,
                        32768,
                        0x7FFFFFFF,
                        0x80000000,
                        0xFFFFFFFF,
                        0x100000000,
                        0x7FFFFFFFFFFFFFFF,
                        0x8000000000000000,
                        0xFFFFFFFFFFFFFFFF,
                        0xFFFFFFFFFFFFFFFE,
                        0xFFFFFFFF80000000};
  int count = 0;
  uint64_t runs = 0;
  for (auto w : {32, 64}) {
    for (int t = 0; t < 10; t++) {
      for (int invert = 0; invert < 2; invert++) {
        for (int imm = 0; imm < 10; imm++) {
          for (int scheme = 0; scheme < 9; scheme++) {
            for (int src = 0; src < 3; src++) {
              Case c;
              c.init(w, t, invert, imm, scheme, src);
              X e;
              const Instr* after = c.ins;
              assert(cb::TryEmit(e, c.ins, &after));
              assert(after == nullptr && e.mapped == unsigned(src != 0));
              e.xor_(e.eax, e.eax);
              e.ret();
              e.L("18");
              e.mov(e.eax, 1);
              e.ret();
              e.ready();
              auto fn = e.getCode<Fn>();
              for (int k = 0; k < 1024; k++) {
                uint64_t a = k < 324 ? special[k % 18] : rng(),
                         b = k < 324 ? special[k / 18] : rng();
                if (k % 13 == 0) {
                  b = a;
                }
                if (imm) {
                  b = w == 32 ? c.in[1].constant.u32 : c.in[1].constant.u64;
                }
                if (imm && k % 17 == 0) {
                  a = b;
                }
                uint8_t actual[64], want[64];
                memset(actual, k & 255, 64);
                memcpy(want, actual, 64);
                for (size_t j = 0; j < c.n; j++) {
                  if (c.stored[j]) {
                    want[c.pick[j]] = oracle(c.preds[j], w, a, b);
                  }
                }
                auto r = fn(a, b, actual);
                if (r != (oracle(c.preds[c.which], w, a, b) != !!invert) ||
                    memcmp(actual, want, 64) != 0) {
                  printf("fail %d %d %d %d %d %d %d\n", w, t, invert, imm,
                         scheme, src, k);
                  return 1;
                }
                runs++;
              }
              ++count;
            }
          }
        }
      }
    }
  }
  printf(
      "PASS %d x64 sequences %llu results and all context bytes %d negative "
      "cases\n",
      count, (unsigned long long)runs, rejected);
}
