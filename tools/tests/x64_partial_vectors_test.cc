// Released under the BSD license in LICENSE.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "xenia/cpu/backend/x64/x64_partial_vectors.h"

namespace pv = xe::cpu::backend::x64::partial_vectors;
using V = std::array<uint8_t, 16>;
struct alignas(16) Constants {
  pv::Tables masks;
  V shuffle{}, fifteen{}, sixteen{}, swap{}, order{}, zero{};
  Constants() {
    for (unsigned j = 0; j < 16; ++j) {
      shuffle[j] = uint8_t(j ^ 3);
      order[j] = uint8_t(j);
    }
    fifteen.fill(15);
    sixteen.fill(16);
    swap.fill(3);
  }
};
enum Kind { Left, Right, Store };

struct Code : Xbyak::CodeGenerator {
  size_t bytes = 0;
  using Fn = void (*)(uint8_t*, V*, const Constants*, uint32_t);
  void OriginalLoad(bool right) {
    Xbyak::Label done;
    if (right) vpxor(xmm4, xmm4);
    mov(edx, 15);
    mov(rcx, r11);
    mov(eax, 15);
    and_(eax, ecx);
    if (right) jz(done);
    or_(rcx, rdx);
    vmovd(xmm0, eax);
    xor_(rcx, rdx);
    vpxor(xmm1, xmm1);
    vmovdqa(xmm3, ptr[rcx]);
    vmovdqa(xmm2, ptr[r10 + offsetof(Constants, shuffle)]);
    vmovdqa(xmm4, ptr[r10 + (right ? offsetof(Constants, sixteen)
                                 : offsetof(Constants, fifteen))]);
    vpshufb(xmm0, xmm0, xmm1);
    vpaddb(xmm2, xmm0);
    if (right) vpcmpgtb(xmm1, xmm4, xmm2);
    else vpcmpgtb(xmm1, xmm2, xmm4);
    vpor(xmm0, xmm1, xmm2);
    vpshufb(xmm4, xmm3, xmm0);
    if (right) L(done);
  }
  void OriginalStore() {
    Xbyak::Label done;
    mov(ecx, 15);
    mov(rax, r11);
    and_(ecx, eax);
    jz(done, T_NEAR);
    and_(rax, -16);
    mov(edx, 16);
    sub(edx, ecx);
    vmovd(xmm1, edx);
    vpshufb(xmm1, xmm1, ptr[r10 + offsetof(Constants, zero)]);
    vpaddb(xmm1, xmm1, ptr[r10 + offsetof(Constants, order)]);
    vpxor(xmm1, xmm1, ptr[r10 + offsetof(Constants, swap)]);
    vpshufb(xmm0, xmm5, xmm1);
    pv::WriteBytes(*this);
    L(done);
  }
  Fn Compile(Kind kind, bool old, unsigned repeats = 1) {
    // Clang's function sanitizer reads eight bytes before indirect call
    // targets. Keep that probe in the mapping without shifting alignment.
    nop(64);
    const auto entry_point = getCurr<Fn>();
#ifdef _WIN32
    mov(r11, rcx);
    mov(r10, r8);
    mov(r8, rdx);
#else
    mov(r11, rdi);
    mov(r10, rdx);
    mov(r8, rsi);
    mov(r9d, ecx);
#endif
    if (kind == Store) vmovdqu(xmm5, ptr[r8]);
    Xbyak::Label again;
    L(again);
    const auto begin = getSize();
    for (unsigned repeat = 0; repeat < repeats; ++repeat) {
      if (kind == Store) {
        if (old) OriginalStore();
        else {
          mov(rax, r11);
          pv::StoreRight(*this, xmm5, r10);
        }
      } else {
        if (old) OriginalLoad(kind == Right);
        else {
          mov(rcx, r11);
          if (kind == Right) pv::Load<true>(*this, xmm4, r10);
          else pv::Load<false>(*this, xmm4, r10);
        }
        vmovdqu(ptr[r8], xmm4);
      }
      if (!repeat) bytes = getSize() - begin;
    }
    dec(r9d);
    jnz(again, T_NEAR);
    ret();
    ready();
    return entry_point;
  }
};

struct Region {
  uint8_t* base;
  size_t page;
  Region() {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    page = info.dwPageSize;
    base = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, page * 3, MEM_RESERVE, PAGE_NOACCESS));
    assert(base);
    auto* active = VirtualAlloc(base + page, page, MEM_COMMIT, PAGE_READWRITE);
    assert(active == base + page);
#else
    page = size_t(sysconf(_SC_PAGESIZE));
    base = static_cast<uint8_t*>(mmap(nullptr, 3 * page, PROT_NONE,
        MAP_PRIVATE | MAP_ANON, -1, 0));
    assert(base != MAP_FAILED);
    const int result = mprotect(base + page, page, PROT_READ | PROT_WRITE);
    assert(!result);
#endif
  }
  ~Region() {
#ifdef _WIN32
    VirtualFree(base, 0, MEM_RELEASE);
#else
    munmap(base, page * 3);
#endif
  }
};
static double Time(Code::Fn fn, Region& region, V& v, const Constants& c,
                   bool aligned) {
  const auto start = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < 1024; ++i) {
    fn(region.base + region.page + (aligned ? 0 : (i & 15)), &v, &c, 192);
  }
  return std::chrono::duration<double, std::nano>(
             std::chrono::steady_clock::now() - start).count() / (1024 * 192 * 4);
}

int main(int argc, char**) {
  Region region;
  const Constants constants;
  std::mt19937_64 rng(89);
  unsigned cases = 0;
  // Exercise Xenia's 32-bit absolute displacement addressing mode too.
  Xbyak::CodeGenerator encoding;
  pv::Load<true>(encoding, encoding.xmm4, uint32_t(0x20000100));
  pv::Load<false>(encoding, encoding.xmm4, uint32_t(0x20000100));
  pv::StoreRight(encoding, encoding.xmm5, uint32_t(0x20000100));
  encoding.ready();
  for (auto kind : {Left, Right, Store}) {
    Code before, after;
    auto old_fn = before.Compile(kind, true);
    auto new_fn = after.Compile(kind, false);
    V v{};
    if (kind != Left) {
      for (auto f : {old_fn, new_fn}) {
        v.fill(0xff);
        // These pages have no read or write permissions.
        f(region.base, &v, &constants, 1);
        f(region.base + 2 * region.page, &v, &constants, 1);
        V expected{};
        if (kind == Store) expected.fill(0xff);
        assert(v == expected);
      }
    }
    for (unsigned n = 0; n < 4096; ++n) {
      auto* memory = region.base + region.page;
      auto* ptr = memory + ((n & 1) ? region.page - 16 : 0);
      V input{}, source{};
      for (auto& value : source) value = uint8_t(rng());
      for (auto& value : input) value = uint8_t(rng());
      for (unsigned pos = 0; pos < 16; ++pos) {
        V expected = input;
        V reg = kind == Store ? source : V{};
        for (unsigned i = 0; i < 16; ++i) {
          if (kind == Left && i + pos < 16) reg[i ^ 3] = input[i + pos];
          if (kind == Right && i + pos >= 16) reg[i ^ 3] = input[i + pos - 16];
          if (kind == Store && i < pos) expected[i] = source[(i + 16 - pos) ^ 3];
        }
        for (auto fn : {old_fn, new_fn}) {
          v = source;
          std::memcpy(ptr, input.data(), 16);
          auto* guard = (n & 1) ? ptr - 16 : ptr + 16;
          std::memset(guard, 0x7b, 16);
          fn(ptr + pos, &v, &constants, 1);
          assert(std::memcmp(ptr, expected.data(), 16) == 0);
          for (unsigned j = 0; j < 16; ++j) assert(guard[j] == 0x7b);
          assert(v == reg);
        }
        ++cases;
      }
    }
    if (argc > 1) {
      Code original, candidate;
      auto a = original.Compile(kind, true, 4);
      auto b = candidate.Compile(kind, false, 4);
      for (bool aligned : {false, true}) {
        std::array<double, 9> old_ns{}, new_ns{};
        for (unsigned i = 0; i < 9; ++i) {
          auto run = [&](bool slow) {
            (slow ? old_ns : new_ns)[i] =
                Time(slow ? a : b, region, v, constants, aligned);
          };
          run(bool(i & 1));
          run(!(i & 1));
        }
        std::sort(old_ns.begin(), old_ns.end());
        std::sort(new_ns.begin(), new_ns.end());
        std::printf("partial %s aligned=%u body %zu/%zu ns %.3f/%.3f\n",
                    kind == Left ? "lvl" : kind == Right ? "lvr" : "stvr",
                    unsigned(aligned), before.bytes, after.bytes, old_ns[4],
                    new_ns[4]);
      }
    }
  }
  std::printf("PASS partial vectors: %u cases, 16 offsets and guard pages\n",
              cases);
}
