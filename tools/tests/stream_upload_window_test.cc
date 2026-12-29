/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#include "xenia/gpu/stream_upload_window.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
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

static void CheckHalves() {
  for (uint32_t p = 0; p < 64; ++p) {
    StreamUploadWindow window;
    auto fault = [&](uint32_t page, uint64_t valid = UINT64_MAX) {
      uint32_t left = 0, right = 63;
      window.Limit(page, valid, left, right);
      assert(left <= page && right >= page);
      return right + 1 - left;
    };
    window.BeginFrame(true);
    assert(fault(p) == 64);
    for (int k = 0; k < 3; ++k) assert(fault(p) == 16);
    for (int k = 0; k < 2; ++k) {
      window.BeginFrame(true);
      assert(fault(p) == 16);
    }
    window.BeginFrame(true);
    assert(fault(p) == 8);
    assert(fault(p ^ 8u) == 16);
    for (int k = 0; k < 31; ++k) {
      window.BeginFrame(true);
      assert(fault(p) == 16);
    }
    window.BeginFrame(true);
    assert(fault(p) == 8);
    auto counts = window.Consume();
    assert(counts.halves == 2 && counts.conflicts == 1);
    window.BeginFrame(true);
    assert(fault(p, uint64_t(7) << ((p ^ 8u) & 56)) == 64);
  }
}

static uint64_t Mask(uint32_t a, uint32_t b) {
  return (UINT64_MAX << (a & 63)) & (UINT64_MAX >> (63 - (b & 63)));
}

static void CheckLocalWrites() {
  StreamUploadWindow window;
  for (uint32_t k : {0u, 1u, 2047u}) {
    for (uint32_t i = 0; i < 64; ++i) {
      const uint32_t start = k << 6;
      const uint32_t at = start + i;
      auto fault = [&](uint32_t page, uint64_t valid = UINT64_MAX) {
        uint32_t a = start, b = start + 63;
        window.Limit(page, valid, a, b);
        assert(start <= a && a <= page && page <= b && b <= start + 63);
        return b - a + 1;
      };
      window.BeginFrame(false, true);
      window.Consume();
      for (unsigned j = 1; j <= 14; ++j) {
        window.BeginFrame(true, true);
        assert(fault(at) == (j == 1 ? 64u : j < 4 ? 16u : j < 6 ? 8u
                                             : j < 12 ? 4u : 2u));
      }
      const auto counts = window.Consume();
      assert(counts.local == 9 && counts.local_kept == 42);
      assert(fault(at ^ 2u) >= 8);
      assert(window.Consume().local_conflicts == 1);
      for (unsigned n = 1; n < 32; ++n) {
        window.BeginFrame(true, true);
        assert(fault(at) >= 8);
      }
      window.BeginFrame(true, true);
      assert(fault(at) == 2);
      window.BeginFrame(true, true);
      assert(fault(at, Mask(at, at)) == 64);
      window.BeginFrame(true, false);
      assert(fault(at) == 64);
      for (unsigned j = 0; j < 15; ++j) {
        window.BeginFrame(true, false);
        assert(fault(at) >= 8);
      }
      assert(!window.Consume().local_conflicts);
    }
  }
}

// Model independent writes, rewrites during submission, rotating buffers
// and sweeps with GPU-owned pages at arbitrary boundaries. The reader copies
// only invalid entries. Every returned value must match the writer's value.
static void CheckWriteVisibility() {
  StreamUploadWindow window;
  std::mt19937 random(301405);
  uint32_t actual[64] = {}, expected[64] = {};
  uint64_t valid = UINT64_MAX;
  uint64_t owner = 0;
  uint32_t changed = 0, protected_hits = 0;
  for (uint32_t frame = 1; frame <= 24000; ++frame) {
    window.BeginFrame(true, (frame % 601) != 0);
    const uint32_t block = ((frame / 64) & 2047) << 6;
    if (!(frame & 63)) {
      owner = uint64_t(random()) & random();
      owner |= (uint64_t(random()) & random()) << 32;
      valid = UINT64_MAX;
      std::copy_n(expected, 64, actual);
    }
    // Alternate a fixed producer with unpredictable writes.
    const uint32_t begin = (frame / 32) & 63;
    const uint32_t n = (frame & 31) < 22 ? 1 : (1 + random() % 64);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t index = ((frame & 1 ? begin : begin + (i ? random() : 0)) + i) & 63;
      const uint64_t bit = UINT64_C(1) << index;
      if (owner & bit) continue;
      if (valid & bit) {
        uint32_t a = index, b = index;
        while (a && !(owner & (UINT64_C(1) << (a - 1)))) --a;
        while (b < 63 && !(owner & (UINT64_C(1) << (b + 1)))) ++b;
        const uint32_t first = a + block, last = b + block;
        a += block;
        b += block;
        window.Limit(block + index, valid, a, b);
        assert(first <= a && a <= index + block && index + block <= b &&
               b <= last && !(Mask(a, b) & owner));
        valid &= ~Mask(a, b);
        ++protected_hits;
      }
      expected[index] = ++changed;
      if (!(i & 7)) {
        for (unsigned j = 0; j < 64; ++j) {
          if (valid & (UINT64_C(1) << j)) assert(actual[j] == expected[j]);
        }
      }
    }
    for (unsigned i = 0; i < 64; ++i) {
      if (!(valid & (UINT64_C(1) << i))) actual[i] = expected[i];
      assert(actual[i] == expected[i]);
    }
    valid = UINT64_MAX;
  }
  const auto counts = window.Consume();
  assert(counts.local > 500 && counts.local_conflicts > 0);
  assert(changed > 100000 && protected_hits > 10000);
  std::printf("PASS localized invalidations, %u writes, %u protected writes, "
              "%u smaller ranges, %u extra retained pages, %u follow-up writes\n",
              changed, protected_hits, counts.local, counts.local_kept,
              counts.local_conflicts);
}

int main() {
  CheckLocalWrites();
  CheckWriteVisibility();
  CheckHalves();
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
