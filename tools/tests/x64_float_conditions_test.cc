// Standalone x64 regression test for both argument evaluation orders.
// Build with C++20, AVX, XBYAK_ENABLE_OMITTED_OPERAND and the project root,
// src and third_party/llvm/include on the include path.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "xenia/cpu/backend/x64/x64_float_conditions.h"

#include "xenia/cpu/backend/x64/x64_single_load.h"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <utility>
#include <random>

using namespace xe::cpu::hir;
namespace fc = xe::cpu::backend::x64::float_conditions;
constexpr size_t kCR = offsetof(xe::cpu::ppc::PPCContext, cr0);

struct Host : Xbyak::CodeGenerator {
  static constexpr unsigned GPR_COUNT = 7;
  template <typename Reg>
  void SetupReg(const Value* v, Reg& r) {
    r = Reg(v->reg.index);
  }
  Xbyak::Reg64 GetContextReg() const {
#ifdef _WIN32
    return r8;
#else
    return rdi;
#endif
  }
  unsigned mapped = 0;
  void MarkSourceOffset(const Instr* i) {
    assert(i->src1.offset == 0x1010);
    ++mapped;
  }
};

// HIR after register allocation. The probes are commutative, but the three
// comparisons are ordered. Do not derive their operands from the first probe.
struct Field {
  Instr i[17]{};
  OpcodeInfo info[17]{};
  Value x{}, y{}, z{}, one{}, out[15]{};
  Value::Use links[24]{};
  unsigned used = 0;
  void use(int source, Instr* reader, Value*& slot) {
    slot = &out[source];
    auto& link = links[used++];
    link.instr = reader;
    link.next = slot->use_head;
    if (link.next) link.next->prev = &link;
    slot->use_head = &link;
  }
  Field(unsigned field, bool reverse, bool swap_or) {
    x.type = y.type = z.type = FLOAT64_TYPE;
    x.reg.index = 0;
    y.reg.index = 1;
    z.reg.index = 2;
    one.set_constant(int8_t(1));
    constexpr Opcode ops[] = {
        OPCODE_IS_NAN,         OPCODE_IS_NAN,        OPCODE_OR,
        OPCODE_STORE_CONTEXT,  OPCODE_XOR,           OPCODE_COMPARE_SLT,
        OPCODE_AND,            OPCODE_STORE_CONTEXT, OPCODE_COMPARE_SGT,
        OPCODE_AND,            OPCODE_STORE_CONTEXT, OPCODE_COMPARE_EQ,
        OPCODE_AND,            OPCODE_STORE_CONTEXT, OPCODE_RETURN};
    for (int j = 0; j < 15; ++j) {
      info[j].num = ops[j];
      i[j].opcode = &info[j];
      if (j) {
        i[j - 1].next = &i[j];
        i[j].prev = &i[j - 1];
      }
      if (j < 14 && ops[j] != OPCODE_STORE_CONTEXT) {
        i[j].dest = &out[j];
        out[j].type = INT8_TYPE;
        out[j].def = &i[j];
      }
    }
    i[0].src1.value = reverse ? &y : &x;
    i[1].src1.value = reverse ? &x : &y;
    use(swap_or, &i[2], i[2].src1.value);
    use(!swap_or, &i[2], i[2].src2.value);
    i[3].src1.offset = kCR + field * 4 + 3;
    use(2, &i[3], i[3].src2.value);
    use(2, &i[4], i[4].src1.value);
    i[4].src2.value = &one;
    for (int b = 0; b < 3; ++b) {
      int n = 5 + 3 * b;
      i[n].src1.value = &x;
      i[n].src2.value = &y;
      use(n, &i[n + 1], i[n + 1].src1.value);
      use(4, &i[n + 1], i[n + 1].src2.value);
      i[n + 2].src1.offset = kCR + field * 4 + b;
      use(n + 1, &i[n + 2], i[n + 2].src2.value);
    }
  }
};

// kSync branches have both a source marker and a context barrier.
// Execute the emitted branch and verify that the complete CR is still saved.
static unsigned branch_cases(const uint64_t* special) {
  unsigned cases = 0;
  using Fn = int (*)(double, double, uint8_t*);
  for (int test = 0; test < 4; ++test) {
    for (unsigned field = 0; field < 8; ++field) {
      for (bool inv : {false, true}) {
        for (int bad = 0; bad < 6; ++bad) {
          Field v(field, field & 1, field & 2);
          v.info[14].num = OPCODE_SOURCE_OFFSET;
          v.info[15].num = OPCODE_CONTEXT_BARRIER;
          v.info[16].num = inv ? OPCODE_BRANCH_FALSE : OPCODE_BRANCH_TRUE;
          for (int j = 15; j <= 16; ++j) {
            v.i[j].opcode = &v.info[j];
            v.i[j - 1].next = &v.i[j];
            v.i[j].prev = &v.i[j - 1];
          }
          v.i[14].src1.offset = 0x1010;
          Label label{};
          label.id = 17;
          v.i[16].src2.label = &label;
          int result = test == 3 ? 2 : 6 + 3 * test;
          v.out[result].reg.index = 0;
          v.use(result, &v.i[16], v.i[16].src1.value);
          if (bad == 1) v.i[15].backend_flags = 1;
          if (bad == 2) v.i[15].block = reinterpret_cast<Block*>(uintptr_t(8));
          if (bad == 3) v.info[15].num = OPCODE_ADD;
          if (bad == 4) v.i[14].flags = 1;
          if (bad == 5) v.i[16].block = reinterpret_cast<Block*>(uintptr_t(8));
          Host h;
          const Instr* tail = v.i;
          unsigned entered = 0;
          const bool ok = fc::TryEmit(h, v.i, &tail, [&] { ++entered; });
          if (bad) {
            assert(!ok && !entered && !h.mapped && !h.getSize() && tail == v.i);
            continue;
          }
          assert(ok && !tail && entered == 1 && h.mapped == 1);
          h.xor_(h.eax, h.eax);
          h.ret();
          h.L("17");
          h.mov(h.eax, 1);
          h.ret();
          h.ready();
          auto fn = h.getCode<Fn>();
          std::mt19937_64 rng(7597 + field);
          for (unsigned k = 0; k < 4096; ++k) {
            double a = std::bit_cast<double>(k < 144 ? special[k % 12] : rng());
            double b = std::bit_cast<double>(k < 144 ? special[k / 12] : rng());
            if (k >= 144 && k % 7 == 0) b = a;
            std::array<uint8_t, kCR + 40> got, want;
            got.fill(0x5a);
            want = got;
            int bit = (std::isnan(a) || std::isnan(b)) ? 3
                      : a < b ? 0 : a > b ? 1 : 2;
            auto p = want.data() + kCR + field * 4;
            std::memset(p, 0, 4);
            p[bit] = 1;
            assert(fn(a, b, got.data()) == ((bit == test) != inv));
            assert(got == want);
            ++cases;
          }
        }
      }
    }
  }
  return cases;
}

static void reject(int kind, bool reverse) {
  Field v(3, reverse, false);
  switch (kind) {
    case 0: v.i[0].src1.value = &v.z; break;
    case 1: v.i[1].src1.value = v.i[0].src1.value; break;
    case 2: v.i[8].src1.value = &v.y; break;
    case 3: std::swap(v.i[5].src1.value, v.i[5].src2.value); break;
    case 4: v.i[13].src1.offset += 4; break;
    case 5: v.i[11].src2.value = &v.z; break;
    case 6: v.info[1].num = OPCODE_ADD; break;
    case 7: v.i[4].backend_flags = 1; break;
    case 8: v.use(0, &v.i[14], v.i[14].src1.value); break;
    case 9: v.i[2].src2.value = v.i[2].src1.value; break;
    case 10: v.x.type = FLOAT32_TYPE; break;
    case 11: v.i[6].next = nullptr; break;
    default: assert(false);
  }
  Host h;
  const Instr* tail = v.i;
  assert(!fc::TryEmit(h, v.i, &tail, [] { assert(false); }));
  assert(tail == v.i && !h.getSize());
}

// Compare the translated single-precision load against the existing
// unordered test and bit repair, including all MXCSR status bits.
static void CheckSingleLoads() {
  using namespace xe::cpu::backend::x64;
  using Fn = uint64_t (*)(uint32_t);
  auto build = [](Host& h, bool optimized) {
#ifndef _WIN32
    h.mov(h.ecx, h.edi);
#endif
    h.vmovd(h.xmm0, h.ecx);
    Xbyak::Label resume, cold;
    if (optimized) {
      single_load::Expand(h, h.xmm0, cold, resume);
    } else {
      h.vucomiss(h.xmm0, h.xmm0);
      h.jp(cold, h.T_NEAR);
      h.vcvtss2sd(h.xmm0, h.xmm0);
      h.L(resume);
    }
    h.vmovq(h.rax, h.xmm0);
    h.ret();
    h.L(cold);
    if (optimized) {
      single_load::ExpandNaN(h, h.xmm0, resume);
    } else {
      h.vcvtss2sd(h.xmm0, h.xmm0);
      h.vmovq(h.rax, h.xmm0);
      h.btr(h.rax, 51);
      h.shr(h.ecx, 22);
      h.and_(h.ecx, 1);
      h.shl(h.rcx, 51);
      h.or_(h.rax, h.rcx);
      h.ret();
    }
    h.ready();
    return h.getCode<Fn>();
  };
  Host a, b;
  const auto older = build(a, false), faster = build(b, true);
  const auto saved = _mm_getcsr();
  constexpr uint32_t samples[] = {
      0u, 1u, 0x007FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0x7F800000u,
      0x7F800001u, 0x7FBFFFFFu, 0x7FC00000u, 0x7FFFFFFFu};
  std::mt19937 rng(272);
  for (uint32_t mode = 0; mode < 16; ++mode) {
    uint32_t csr = 0x1F80u | ((mode & 3) << 13) |
                   ((mode & 4) ? 0x40u : 0u) | ((mode & 8) ? 0x8000u : 0u);
    for (uint32_t j = 0; j < 65536; ++j) {
      uint32_t n = j < 20 ? (samples[j / 2] | ((j & 1u) << 31))
                          : uint32_t(rng());
      if ((j & 15) == 7) n |= 0x7F800000u;
      _mm_setcsr(csr);
      uint64_t expected = older(n);
      auto flags = _mm_getcsr();
      _mm_setcsr(csr);
      uint64_t actual = faster(n);
      assert(expected == actual && flags == _mm_getcsr());
    }
  }
  _mm_setcsr(saved);
  std::puts("PASS 1048576 scalar loads, all rounding and denormal modes");
}

int main() {
  CheckSingleLoads();
  using Fn = void (*)(double, double, uint8_t*);
  constexpr uint64_t special[] = {
      0, 0x8000000000000000ull, 1, 0x8000000000000001ull,
      0x3ff0000000000000ull, 0xbff0000000000000ull,
      0x7ff0000000000000ull, 0xfff0000000000000ull,
      0x7ff8000000000001ull, 0xfff8000000000002ull,
      0x7ff0000000000001ull, 0xfff0000000000001ull};
  unsigned cases = 0;
  auto original = _mm_getcsr();
  _mm_setcsr(0x1f80);
  for (bool reverse : {false, true}) {
    for (int k = 0; k < 12; ++k) reject(k, reverse);
    for (bool swap_or : {false, true}) {
      for (unsigned field = 0; field < 8; ++field) {
        Field v(field, reverse, swap_or);
        Host h;
        unsigned entered = 0;
        const Instr* tail = v.i;
        assert(fc::TryEmit(h, v.i, &tail, [&] { ++entered; }));
        assert(entered == 1 && tail == &v.i[14]);
        h.ret();
        h.ready();
        auto fn = h.getCode<Fn>();
        std::mt19937_64 rng(3117753 + field);
        for (unsigned k = 0; k < 4096; ++k) {
          auto a = std::bit_cast<double>(k < 144 ? special[k % 12] : rng());
          auto b = std::bit_cast<double>(k < 144 ? special[k / 12] : rng());
          if (k >= 144 && k % 7 == 0) b = a;
          std::array<uint8_t, kCR + 40> got, expected;
          got.fill(0x5a);
          expected = got;
          fn(a, b, got.data());
          unsigned bit = (std::isnan(a) || std::isnan(b)) ? 3
                         : a < b ? 0 : a > b ? 1 : 2;
          auto p = expected.data() + kCR + field * 4;
          std::memset(p, 0, 4);
          p[bit] = 1;
          assert(got == expected);
          ++cases;
        }
      }
    }
  }
  unsigned branches = branch_cases(special);
  _mm_setcsr(original);
  std::printf("PASS %u FP branches with kSync markers, 320 rejections\n",
              branches);
  std::printf("PASS %u FP comparisons in both probe orders, 24 rejected patterns\n",
              cases);
}
