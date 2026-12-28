// Standalone C++20 regression test. No D3D device or title content needed.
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
#include <memory>
#include <random>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "src/xenia/gpu/d3d12/draw_constant_copy.h"

namespace {
using xe::gpu::d3d12::CopyDrawConstants;

struct Page {
  uint8_t* data;
  size_t size;
  Page() {
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    size = info.dwPageSize;
    data = static_cast<uint8_t*>(VirtualAlloc(
        nullptr, size * 3, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS));
    DWORD old;
    assert(data && VirtualProtect(data + size, size, PAGE_READWRITE, &old));
#else
    size = size_t(sysconf(_SC_PAGESIZE));
    data = static_cast<uint8_t*>(mmap(nullptr, size * 3, PROT_NONE,
                                      MAP_ANON | MAP_PRIVATE, -1, 0));
    assert(data != MAP_FAILED && mprotect(data + size, size,
                                          PROT_READ | PROT_WRITE) == 0);
#endif
    data += size;
  }
  ~Page() {
#ifdef _WIN32
    assert(VirtualFree(data - size, 0, MEM_RELEASE));
#else
    assert(munmap(data - size, size * 3) == 0);
#endif
  }
  Page(const Page&) = delete;
  Page& operator=(const Page&) = delete;
};

template <size_t Size>
void Validate() {
  std::mt19937 random(4981);
  Page from, to;
  std::vector<uint8_t> reference(to.size);
  assert(from.size == to.size && to.size >= Size + 256);
  for (uint32_t pass = 0; pass < 2; ++pass) {
    std::vector<uint8_t> bytes(from.size);
    for (auto& v : bytes) v = uint8_t(random());
    std::memcpy(from.data, bytes.data(), from.size);
    for (size_t src = 0; src <= 64; ++src) {
      for (size_t dst = 0; dst <= 64; ++dst) {
        const size_t in = src == 64 ? from.size - Size : src;
        const size_t out = dst == 64 ? to.size - Size : dst;
        std::memset(to.data, pass ? 0xDF : 0x20, to.size);
        std::memset(reference.data(), pass ? 0xDF : 0x20, reference.size());
        std::memcpy(reference.data() + out, bytes.data() + in, Size);
        CopyDrawConstants<Size>(to.data + out, from.data + in);
        assert(!std::memcmp(to.data, reference.data(), to.size));
        assert(!std::memcmp(from.data, bytes.data(), from.size));
      }
    }
  }
}

#if defined(_MSC_VER) && defined(_M_X64)
template <size_t Size, bool New>
__declspec(noinline) void WriteBlocks(uint8_t* dst, const uint8_t* src,
                                      size_t count) {
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* s = src + ((i * 4) & 252);
    if constexpr (New) {
      CopyDrawConstants<Size>(dst, s);
    } else {
      __movsq(reinterpret_cast<unsigned __int64*>(dst),
              reinterpret_cast<const unsigned __int64*>(s), Size / 8);
    }
    dst += (Size + 255u) & ~size_t(255);
  }
}

// Measure on the build host only. Report the distribution without imposing
// a timing gate on shared CI hardware. A write-combined allocation exercises
// the write-only access pattern normally used by an upload heap.
template <size_t Size>
void Benchmark(bool streaming) {
  constexpr size_t count = 8192;
  constexpr size_t stride = (Size + 255u) & ~size_t(255);
  auto* dst = static_cast<uint8_t*>(VirtualAlloc(
      nullptr, count * stride, MEM_COMMIT | MEM_RESERVE,
      PAGE_READWRITE | (streaming ? PAGE_WRITECOMBINE : 0)));
  if (!dst && streaming) {
    std::puts("Write-combined allocation is unavailable");
    return;
  }
  assert(dst);
  alignas(64) std::array<uint8_t, 1024> source;
  std::mt19937 random(1987);
  for (auto& b : source) b = uint8_t(random());
  std::array<double, 24> ratios;
  double totals[2]{};
  for (int pair = -2; pair < 24; ++pair) {
    double dt[2]{};
    for (int i = 0; i < 2; ++i) {
      const int mode = (i + pair + 2) & 1;
      source[0] = uint8_t(random());
      auto begin = std::chrono::steady_clock::now();
      if (mode) {
        WriteBlocks<Size, true>(dst, source.data(), count);
      } else {
        WriteBlocks<Size, false>(dst, source.data(), count);
      }
      _mm_sfence();
      dt[mode] = std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - begin).count();
      if (pair >= 0) totals[mode] += dt[mode];
      for (size_t j : {size_t(0), count / 2, count - 1}) {
        assert(!std::memcmp(dst + j * stride,
                            source.data() + ((j * 4) & 252), Size));
      }
    }
    if (pair >= 0) ratios[pair] = dt[1] / dt[0];
  }
  std::sort(ratios.begin(), ratios.end());
  std::printf("BLOCK_COPY bytes=%zu wc=%d old_us=%.2f new_us=%.2f "
              "median_ratio=%.4f pairs=24\n", Size, int(streaming),
              totals[0] / 24, totals[1] / 24,
              0.5 * (ratios[11] + ratios[12]));
  assert(VirtualFree(dst, 0, MEM_RELEASE));
}
#endif
}  // namespace

int main() {
  Validate<160>();
  Validate<768>();
  std::puts("PASS 16900 exact shader copies with source and destination guards");
#if defined(_MSC_VER) && defined(_M_X64)
  for (bool streaming : {false, true}) {
    Benchmark<160>(streaming);
    Benchmark<768>(streaming);
  }
#endif
}
