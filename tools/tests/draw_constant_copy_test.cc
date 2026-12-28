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
#include "src/xenia/gpu/d3d12/draw_fetch_plan.h"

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

using xe::gpu::d3d12::FetchUploadPlan;

struct Stage {
  uint32_t mask;
  uint32_t FetchConstantLines() const { return mask; }
};

// Independent byte reference: neither the vertex nor the texture calculation
// below uses the production code's bit scanning or first/last line formula.
void CheckFetchLines() {
  constexpr uint32_t all = FetchUploadPlan::kAll;
  static_assert(all == 4095);
  struct Binding {
    uint32_t fetch_constant;
  };
  auto check = [](uint32_t vertex, uint32_t texture) {
    FetchUploadPlan plan;
    uint32_t vertex_map[3]{};
    uint32_t expected = 0;
    auto include = [&](uint32_t slot, uint32_t bytes) {
      for (uint32_t i = 0; i < bytes; ++i) {
        expected |= 1u << ((slot * bytes + i) / 64);
      }
    };
    std::vector<Binding> bindings;
    if (vertex < 96) {
      vertex_map[vertex / 32] |= 1u << (vertex % 32);
      include(vertex, 8);
    }
    if (texture < 32) {
      bindings.push_back({texture});
      include(texture, 24);
    }
    assert(plan.Lines(vertex_map, bindings) == expected);
    assert(plan.Lines(vertex_map, bindings) == expected);
  };
  for (uint32_t v = 0; v <= 96; ++v) {
    for (uint32_t t = 0; t <= 32; ++t) check(v, t);
  }
  uint32_t vertex_map[3]{};
  for (uint32_t invalid : {32u, 35u, UINT32_MAX}) {
    FetchUploadPlan plan;
    const Binding malformed[] = {{0}, {invalid}};
    assert(plan.Lines(vertex_map, malformed) == all);
  }
  Stage vs{0}, ps{0};
  assert(FetchUploadPlan::Required<Stage>(nullptr, &ps) == all);
  assert(FetchUploadPlan::Required<Stage>(&vs, nullptr) == all);
  assert(FetchUploadPlan::Required(&vs, &ps) == all);
  vs.mask = 1;
  ps.mask = 4096;
  assert(FetchUploadPlan::Required(&vs, &ps) == all);

  Page src, dst;
  std::mt19937 rng(45676);
  std::vector<uint8_t> data(src.size), expected(dst.size);
  for (auto& byte : data) byte = uint8_t(rng());
  std::memcpy(src.data, data.data(), data.size());
  assert(src.size == dst.size && src.size >= 1024);
  for (uint32_t mask = 0; mask <= all + 2; ++mask) {
    const uint32_t valid = mask && mask <= all ? mask : all;
    for (int pass = 0; pass < 3; ++pass) {
      size_t in = pass == 0 ? 0 : pass == 1 ? src.size - 768 : rng() % 64;
      size_t out = pass == 0 ? dst.size - 768 : pass == 1 ? 0 : rng() % 64;
      std::memset(dst.data, 0x97, dst.size);
      std::memset(expected.data(), 0x97, expected.size());
      for (uint32_t i = 0; i < 768; ++i) {
        if ((valid >> (i / 64)) & 1) expected[out + i] = data[in + i];
      }
      FetchUploadPlan::Copy(dst.data + out, src.data + in, mask);
      assert(!std::memcmp(dst.data, expected.data(), expected.size()));
      assert(!std::memcmp(src.data, data.data(), data.size()));
    }
  }

  // Change shaders without changing registers, then invalidate an allocation.
  // Poison each new slice, including all the lines its producer did not need.
  uint32_t present = 0;
  for (uint32_t i = 0; i != 100000; ++i) {
    bool dirty = (i % 13) == 0;
    if (dirty) src.data[rng() % 768] ^= 0xFF;
    vs.mask = rng() & all;
    ps.mask = (i % 3) ? (rng() & all) : 0;
    const uint32_t used = vs.mask | ps.mask;
    const uint32_t needed = FetchUploadPlan::Required(&vs, &ps);
    assert(needed == (used ? used : all));
    if (dirty || (needed & ~present)) {
      std::memset(dst.data, 0x42, 768);
      FetchUploadPlan::Copy(dst.data, src.data, needed);
      present = needed;
    }
    for (uint32_t line = 0; line < 12; ++line) {
      if ((needed >> line) & 1) {
        assert(!std::memcmp(src.data + 64 * line, dst.data + 64 * line, 64));
      }
    }
  }
  std::puts("PASS exhaustive fetch masks, guards and 100000 shader switches");
}

#if defined(_MSC_VER) && defined(_M_X64)
constexpr std::array<uint32_t, 8> kFetchMasks{
    0x800, 0x801, 0x803, 0x807, 0x80F, 0x81F, 0x83F, 0x807};

template <bool Partial>
__declspec(noinline) void WriteFetch(uint8_t* dst, const uint8_t* src,
                                     size_t count) {
  for (size_t i = 0; i < count; ++i, dst += 768) {
    const uint8_t* s = src + ((i * 4) & 252);
    if constexpr (Partial) {
      FetchUploadPlan::Copy(dst, s, kFetchMasks[i % kFetchMasks.size()]);
    } else {
      CopyDrawConstants<768>(dst, s);
    }
  }
}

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
template <size_t Size, bool Fetch = false>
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
      if constexpr (Fetch) {
        static_assert(Size == 768);
        if (mode) {
          WriteFetch<true>(dst, source.data(), count);
        } else {
          WriteFetch<false>(dst, source.data(), count);
        }
      } else if (mode) {
        WriteBlocks<Size, true>(dst, source.data(), count);
      } else {
        WriteBlocks<Size, false>(dst, source.data(), count);
      }
      _mm_sfence();
      dt[mode] = std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - begin).count();
      if (pair >= 0) totals[mode] += dt[mode];
      for (size_t j : {size_t(0), count / 2, count - 1}) {
        const uint8_t* block = dst + j * stride;
        const uint8_t* input = source.data() + ((j * 4) & 252);
        if constexpr (Fetch) {
          const auto mask = mode ? kFetchMasks[j % kFetchMasks.size()]
                                 : FetchUploadPlan::kAll;
          for (uint32_t line = 0; line < 12; ++line) {
            if ((mask >> line) & 1) {
              assert(!std::memcmp(block + line * 64, input + line * 64, 64));
            }
          }
        } else {
          assert(!std::memcmp(block, input, Size));
        }
      }
    }
    if (pair >= 0) ratios[pair] = dt[1] / dt[0];
  }
  std::sort(ratios.begin(), ratios.end());
  std::printf("%s bytes=%zu wc=%d old_us=%.2f new_us=%.2f "
              "median_ratio=%.4f pairs=24\n",
              Fetch ? "FETCH_LINES" : "BLOCK_COPY", Size, int(streaming),
              totals[0] / 24, totals[1] / 24,
              0.5 * (ratios[11] + ratios[12]));
  assert(VirtualFree(dst, 0, MEM_RELEASE));
}
#endif
}  // namespace

int main() {
  Validate<160>();
  Validate<768>();
  CheckFetchLines();
  std::puts("PASS 16900 exact shader copies with source and destination guards");
#if defined(_MSC_VER) && defined(_M_X64)
  for (bool streaming : {false, true}) {
    Benchmark<160>(streaming);
    Benchmark<768>(streaming);
    Benchmark<768, true>(streaming);
  }
#endif
}
