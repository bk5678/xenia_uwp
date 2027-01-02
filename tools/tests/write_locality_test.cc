// Released under the BSD license. See LICENSE for details.
#include "xenia/gpu/write_locality.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <random>

#include "xenia/gpu/stream_upload_window.h"

using xe::gpu::WriteLocality;

static void CheckRanges() {
  WriteLocality w;
  std::mt19937 g(41);
  for (unsigned trial = 0; trial < 500000; ++trial) {
    const uint32_t page = g() & ((512u << 8) - 1);
    const uint32_t a = page & 63;
    const uint32_t first = page - (g() % (a + 1));
    const uint32_t last = page + (g() % (64 - a));
    const uint64_t valid = (uint64_t(g()) << 32) | g();
    const bool on = (trial % 200) != 0;
    w.Begin(on);
    auto lo = first, hi = last;
    w.Limit(page, valid, lo, hi);
    assert(first <= lo && lo <= page && page <= hi && hi <= last);
    if (!on) assert(lo == first && hi == last);
    auto l2 = first, h2 = last;
    w.Limit(page, valid, l2, h2);
    assert(first == l2 && h2 == last);
  }
  w.Begin(true);
  for (auto i : {0u, 1u, 63u, 65535u, 131071u, UINT32_MAX}) {
    uint32_t l = 0, h = UINT32_MAX;
    w.Limit(i, ~uint64_t(0), l, h);
    assert(l == 0 && h == UINT32_MAX);
  }
}

static void CheckSweep() {
  WriteLocality w;
  auto apply = [&](unsigned p) {
    uint32_t lo = 0, hi = 63;
    w.Limit(p, UINT64_MAX, lo, hi);
    return hi - lo + 1;
  };
  w.Begin(true);
  assert(apply(55) == 12);
  assert(apply(41) == 64);
  for (unsigned i = 0; i < 47; ++i) {
    w.Begin(true);
    assert(apply(55) == 64);
  }
  w.Begin(true);
  assert(apply(55) == 4);
  assert(apply(62) == 64);
  assert(w.Consume().retries == 2);
  w.Begin(false);
  assert(apply(55) == 64);
}

struct Totals {
  uint64_t faults = 0, pages = 0;
};

// Each real CPU write to a watched page must still cause an invalidation.
// Restore pages only at the simulated graphics demand, not when touched.
static Totals Replay(unsigned mode, bool enabled) {
  WriteLocality w;
  xe::gpu::StreamUploadWindow windows;
  std::mt19937 g(324);
  Totals r;
  for (unsigned frame = 0; frame < 1000; ++frame) {
    w.Begin(enabled);
    windows.BeginFrame(true, true);
    for (unsigned block = 0; block < 72; ++block) {
      uint64_t live = UINT64_MAX;
      auto write = [&](uint32_t pos) {
        if ((live >> pos) & 1) {
          ++r.faults;
          uint32_t lo = block * 64, hi = lo + 63;
          const unsigned page = lo + pos;
          windows.Limit(page, live, lo, hi);
          w.Limit(page, live, lo, hi);
          assert(page >= lo && page <= hi);
          const uint64_t dirty = (UINT64_MAX << (lo & 63)) &
                                 (UINT64_MAX >> (63 - (hi & 63)));
          r.pages += std::popcount(live & dirty);
          live &= ~dirty;
        }
        assert(!((live >> pos) & 1));
      };
      if (mode == 0) {
        write((block * 11 + frame % 2) & 63);
      } else if (mode == 1) {
        for (unsigned n = 0; n < 64; ++n) write(n);
      } else if (mode == 2) {
        for (int n = 63; n >= 0; --n) write(n);
      } else if (mode == 3) {
        for (int n = 0; n < 16; ++n) write(g() & 63);
      } else {
        const uint32_t start = 16 + (frame * 3 + block) % 28;
        for (uint32_t n = start; n < 64; ++n) write(n);
      }
    }
  }
  auto t = w.Consume();
  std::printf("pattern=%u on=%u faults=%llu pages=%llu trims=%u retries=%u\n",
              mode, unsigned(enabled), (unsigned long long)r.faults,
              (unsigned long long)r.pages, t.trims, t.retries);
  return r;
}

int main() {
  CheckRanges();
  CheckSweep();
  for (unsigned mode = 0; mode < 5; ++mode) {
    const auto old = Replay(mode, false);
    const auto now = Replay(mode, true);
    assert(now.faults * 1000 < old.faults * 1001);
    if (mode == 0 || mode == 4) assert(now.pages * 5 < old.pages * 4);
  }
}
