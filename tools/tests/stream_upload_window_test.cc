/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#include "xenia/gpu/stream_upload_window.h"

#include <cassert>
#include <cstdio>
#include <random>

using xe::gpu::StreamUploadWindow;

static void CheckBoundaries() {
  StreamUploadWindow window;
  for (uint32_t offset : {0u, 64u, 128u, 2047u * 64u}) {
    for (uint32_t i = 0; i < 64; ++i) {
      window.BeginFrame(false);
      window.BeginFrame(true);
      const uint32_t at = offset + i;
      uint32_t left = offset, right = offset + 63;
      window.Limit(at, UINT64_MAX, left, right);
      assert(left == offset && right == offset + 63);
      for (uint32_t lo = offset; lo <= at; ++lo) {
        for (uint32_t hi = at; hi < offset + 64; ++hi) {
          left = lo;
          right = hi;
          window.Limit(at, UINT64_MAX, left, right);
          assert(left >= lo && right <= hi);
          assert(left <= at && at <= right);
          if (lo == offset && hi == offset + 63) {
            assert(left == (at & ~15u) && right == (at | 15u));
          }
        }
      }
      window.BeginFrame(false);
      left = offset;
      right = offset + 63;
      window.Limit(at, UINT64_MAX, left, right);
      assert(left == offset && right == offset + 63);
    }
  }
}

static void CheckCooldown() {
  StreamUploadWindow window;
  window.BeginFrame(true);
  auto fault = [&](uint32_t page, uint64_t valid = UINT64_MAX) {
    uint32_t left = 0, right = 63;
    window.Limit(page, valid, left, right);
    return right + 1 - left;
  };
  assert(fault(4) == 64);
  assert(fault(4, 1ull << 62) == 64);
  assert(fault(4) == 16);
  assert(fault(25) == 64);
  for (int i = 0; i < 3; ++i) {
    window.BeginFrame(true);
    assert(fault(25) == 64);
  }
  window.BeginFrame(true);
  assert(fault(25) == 16);
  auto counts = window.Consume();
  assert(counts.sweeps == 1 && counts.narrow == 2 && counts.kept == 96);
  assert(!window.Consume().faults);
  assert(fault(4) == 64);
  for (int i = 0; i < 7; ++i) {
    window.BeginFrame(true);
    assert(fault(4) == 64);
  }
  window.BeginFrame(true);
  assert(fault(4) == 16);
}

int main() {
  CheckBoundaries();
  CheckCooldown();
  StreamUploadWindow window;
  std::mt19937 random(1733);
  for (uint32_t i = 0; i < 2000000; ++i) {
    if (!(i & 31)) window.BeginFrame((i % 10001) > 1200);
    const uint32_t page = random() % 131072u;
    auto gpu = (uint64_t(random()) << 32) | random();
    gpu &= (uint64_t(random()) << 32) | random();
    // Limit the initial bounds to CPU pages around the write.
    uint32_t lo = page, hi = page;
    while (lo > (page & ~63u) && !(gpu & (1ull << ((lo - 1) & 63)))) --lo;
    while (hi < (page | 63u) && !(gpu & (1ull << ((hi + 1) & 63)))) ++hi;
    uint32_t first = lo, last = hi;
    window.Limit(page, ~gpu, first, last);
    assert(first <= page && page <= last && first >= lo && last <= hi);
  }
  std::puts("PASS page boundaries, GPU ownership, repetitive writes, sweep "
            "cooldown, off switch");
}
