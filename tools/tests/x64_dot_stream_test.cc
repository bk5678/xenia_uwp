// Executable AVX1 equivalence checks for adjacent VMX dot products.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "xenia/cpu/backend/x64/x64_dot_stream.h"

using namespace xe::cpu::hir;
namespace ds = xe::cpu::backend::x64::dot_stream;
using Context = xe::cpu::ppc::PPCContext;
constexpr uint32_t kStart = uint32_t(offsetof(Context, v));
constexpr uint32_t kMask = kStart + 128 * 16, kQNaN = kMask + 16;
constexpr size_t kWords = (kQNaN + 16) / 4;
struct alignas(32) Registers {
  uint32_t words[kWords];
  void Constants() {
    for (unsigned i = 0; i < 4; ++i) {
      words[kMask / 4 + i] = i < 3 ? UINT32_MAX : 0;
      words[kQNaN / 4 + i] = 0x7FC00000;
    }
  }
};

struct Node {
  OpcodeInfo op{};
  Instr i{};
  Value v{};
  Value::Use use{};
  void Init(Opcode code, unsigned index, Node* next) {
    op.num = code;
    i.opcode = &op;
    v.type = VEC128_TYPE;
    v.reg.index = index;
    v.def = &i;
    i.dest = &v;
    i.next = next ? &next->i : nullptr;
  }
  void Source(Node& math, bool left, uint32_t slot) {
    i.src1.offset = kStart + slot * 16;
    use.instr = &math.i;
    v.use_head = &use;
    if (left) math.i.src1.value = &v;
    else math.i.src2.value = &v;
  }
};

struct Chain {
  Node nodes[8][5];
  Chain(bool xyz, bool flip, unsigned style, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
      auto& v = nodes[i];
      v[0].Init(OPCODE_SOURCE_OFFSET, 0, &v[1]);
      v[0].i.src1.offset = i * 4;
      v[1].Init(OPCODE_LOAD_CONTEXT, 0, &v[2]);
      v[2].Init(OPCODE_LOAD_CONTEXT, 1, &v[3]);
      v[3].Init(xyz ? OPCODE_DOT_PRODUCT_3 : OPCODE_DOT_PRODUCT_4,
                style == 11 ? 1 : i & 1, &v[4]);
      v[4].Init(OPCODE_STORE_CONTEXT, 0,
                i + 1 < count ? &nodes[i + 1][0] : nullptr);
      unsigned a = 6, b = 32 + i, dest = 88 + i;
      if (style == 1) std::swap(a, b);
      if (style == 2 && (i & 1)) std::swap(a, b);
      if (style == 3) b = a;
      if (style == 4 && i == 1) dest = a;
      if (style == 5 && i > 0) b = dest - 1;
      if (style == 6 && (i & 1)) a = b = 127;
      if (style == 7) { a = i; b = i + 1; }
      if (style == 8) { a = i; b = i + 16; }
      if (style == 9) { a = i ? dest - 1 : 2; b = 16 + i; }
      if (style == 10) { a = b = i ? dest - 1 : 5; }
      if (style == 11) { a = dest = 10; b = i; }
      if (style == 12) {
        if (i == 2) dest = a;
        if (i > 2) { b = a; a = 26 + i; }
      }
      v[1].Source(v[3], !flip, flip ? b : a);
      v[2].Source(v[3], flip, flip ? a : b);
      v[4].i.src1.offset = kStart + dest * 16;
      v[4].i.src2.value = &v[3].v;
    }
  }
  bool Plan(ds::Run& r) { return r.Plan(&nodes[0][1].i); }
};

struct Emitter : Xbyak::CodeGenerator {
  static constexpr unsigned XMM_COUNT = 12;
  using Fn = void (*)(Registers*, uint32_t);
  uint32_t markers = 0, saved = 0;
  size_t body;
  Xbyak::Reg64 GetContextReg() const { return r10; }
  static void SetupReg(const Value* v, Xbyak::Xmm& r) {
    assert(uint32_t(v->reg.index) < 2);
    r = Xbyak::Xmm(4 + v->reg.index);
  }
  void MarkSourceOffset(const Instr* i) {
    assert(i->src1.offset == (++markers) * 4);
  }
  void Finish(Xbyak::Xmm dest) {
    // Same result registers and exception rule used by both sequences.
    Xbyak::Label done, splat;
    vmovd(eax, xmm1);
    add(eax, eax);
    cmp(eax, 0xFF000000);
    jb(splat, T_SHORT);
    vmovq(rax, xmm2);
    shr(rax, 52);
    and_(eax, 0x7FF);
    cmp(eax, 0x7FF);
    je(splat, T_SHORT);
    vmovaps(dest, ptr[r10 + kQNaN]);
    jmp(done, T_SHORT);
    L(splat);
    vshufps(dest, xmm1, xmm1, 0);
    L(done);
  }

  void Original(const ds::Product& p) {
    vmovaps(xmm4, ptr[r10 + p.left]);
    vmovaps(xmm5, ptr[r10 + p.right]);
    if (p.xyz) {
      vmovaps(xmm2, ptr[r10 + kMask]);
      vandps(xmm3, xmm4, xmm2);
      vandps(xmm2, xmm5, xmm2);
      vcvtps2pd(ymm0, xmm3);
      vcvtps2pd(ymm1, xmm2);
    } else {
      vcvtps2pd(ymm0, xmm4);
      vcvtps2pd(ymm1, xmm5);
    }
    vmulpd(ymm3, ymm0, ymm1);
    vextractf128(xmm2, ymm3, 1);
    if (p.xyz) {
      vunpckhpd(xmm0, xmm3, xmm3);
      vaddsd(xmm3, xmm3, xmm2);
    } else {
      vaddpd(xmm3, xmm3, xmm2);
      vunpckhpd(xmm0, xmm3, xmm3);
    }
    vaddsd(xmm2, xmm3, xmm0);
    vcvtsd2ss(xmm1, xmm2);
    Xbyak::Xmm dest;
    SetupReg(p.result, dest);
    Finish(dest);
    vmovaps(ptr[r10 + p.target], dest);
  }
  Fn Compile(const ds::Run& r, bool optimized) {
    // Clang's function sanitizer reads eight bytes before indirect call
    // targets. Keep that probe in the mapping without shifting alignment.
    nop(64);
    const auto entry_point = getCurr<Fn>();
#ifdef _WIN32
    mov(r10, rcx);
    mov(r9d, edx);
#else
    mov(r10, rdi);
    mov(r9d, esi);
#endif
    Xbyak::Label loop;
    L(loop);
    size_t start = getSize();
    if (optimized) {
      saved = ds::Emit(
          *this, r, [](Emitter& h) { return h.ptr[h.r10 + kMask]; },
          [](Emitter& h, Xbyak::Xmm dest) { h.Finish(dest); });
    } else {
      for (unsigned j = 0; j < r.count; ++j) Original(r.items[j]);
    }
    body = getSize() - start;
    dec(r9d);
    jnz(loop, T_NEAR);
    vzeroupper();
    ret();
    ready();
    return entry_point;
  }
};

void Reject() {
  ds::Run r;
  Chain c(false, false, 0, 4);
  assert(c.Plan(r) && r.count == 4);
  auto& second = c.nodes[1];
  second[0].i.flags = 1;
  assert(!c.Plan(r));
  second[0].i.flags = 0;
  second[1].i.src1.offset += 4;
  assert(!c.Plan(r));
  second[1].i.src1.offset -= 4;
  second[1].use.next = &second[2].use;
  assert(!c.Plan(r));
  second[1].use.next = nullptr;
  second[3].i.backend_flags = 1;
  assert(!c.Plan(r));
  second[3].i.backend_flags = 0;
  second[3].op.num = OPCODE_DOT_PRODUCT_3;
  assert(!c.Plan(r));
  second[3].op.num = OPCODE_DOT_PRODUCT_4;
  second[4].i.src2.value = &second[2].v;
  assert(!c.Plan(r));
  Chain other(false, false, 8, 4);
  assert(!other.Plan(r));
  Chain square(true, true, 3, 1);
  assert(square.Plan(r) && r.count == 1);
}

double Time(Emitter::Fn fn, Registers& r) {
  constexpr unsigned n = 150000;
  auto start = std::chrono::steady_clock::now();
  fn(&r, n);
  return std::chrono::duration<double, std::nano>(
      std::chrono::steady_clock::now() - start).count() / n;
}

int main(int argc, char**) {
  Reject();
  std::mt19937 rng(337);
  const auto initial = _mm_getcsr();
  constexpr uint32_t edge[] = {0, 1, 0x80000000u, 0x80800001u, 0x3F800000u,
       0x7F800000u, 0xFF800000u, 0x7FA00001u, 0xFFFF1200u, 0x7F7FFFFFu};
  uint32_t cases = 0;
  for (bool xyz : {false, true}) for (bool flip : {false, true}) {
    for (unsigned style = 0; style <= 12; ++style) {
      if (style == 8) continue;  // separate rejection case above
      Chain chain(xyz, flip, style, 8);
      ds::Run run;
      assert(chain.Plan(run) && run.count == 8);
      Emitter old, fast;
      auto baseline = old.Compile(run, false);
      auto changed = fast.Compile(run, true);
      assert(fast.markers == 7 && fast.saved > 0 && fast.saved < 16);
      if (style == 9 || style == 11) assert(fast.saved == 7);
      if (style == 10) assert(fast.saved == 15);
      Registers a{}, b{};
      for (int i = 0; i < 2048; ++i) {
        for (auto& v : a.words) v = (i < 512) ? edge[rng() % 10] : rng();
        a.Constants();
        b = a;
        const uint32_t flags = 0x1F80u | ((i & 3) << 13) |
                               (i & 4 ? 0x8040u : 0u);
        _mm_setcsr(flags);
        baseline(&a, 1);
        const unsigned expected = _mm_getcsr();
        _mm_setcsr(flags);
        changed(&b, 1);
        const unsigned actual = _mm_getcsr();
        _mm_setcsr(initial);
        assert(expected == actual);
        assert(!std::memcmp(a.words, b.words, sizeof(a.words)));
        ++cases;
      }
      if (argc > 1 && !flip && (!style || style == 3 || style == 5 || style >= 9)) {
        for (auto& v : a.words) v = 0x3F000000;
        a.Constants();
        b = a;
        std::array<double, 7> x, y;
        for (unsigned i = 0; i < 7; ++i) {
          if (i & 1) { x[i] = Time(baseline, a); y[i] = Time(changed, b); }
          else { y[i] = Time(changed, b); x[i] = Time(baseline, a); }
        }
        std::sort(x.begin(), x.end());
        std::sort(y.begin(), y.end());
        std::printf("dot%u style %u reused %u/16 body %zu/%zu ns %.2f/%.2f\n",
                    xyz ? 3 : 4, style, fast.saved, old.body, fast.body, x[3], y[3]);
      }
    }
  }
  std::printf("dot streams: %u eight-product chains matched\n", cases);
}
