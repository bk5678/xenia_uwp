// Released under the BSD license in LICENSE.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include "xenia/gpu/watch_ahead.h"

int main() {
  using Watch = xe::gpu::WatchAhead;
  Watch w;
  std::mt19937_64 rng(4095);
  auto yes = [](unsigned, unsigned) { return true; };
  auto no = [](unsigned, unsigned) { return false; };
  for (unsigned width : {0, 1, 4, 8, 16, 32}) {
    for (unsigned n = 0; n < 30000; ++n) {
      w.Begin(width);
      const uint32_t block = rng() % 2048, base = block << 6;
      const auto invalid = rng(), cpu = rng(), denied = rng();
      const bool exact = rng() % 11 == 0;
      w.Invalidate(block, invalid, cpu, exact);
      Watch::Range r = {base + unsigned(rng() % 64), 0};
      r.last = r.first + unsigned(rng() % 5);
      assert(w.Arm(r, denied, no) == r);
      const auto a = w.Arm(r, denied, yes);
      assert(a.first <= r.first && a.last >= r.last);
      if (exact || width < 4 || width > 16 ||
          r.first / width != r.last / width) assert(a == r);
      if (a != r) {
        assert(a.first / width == a.last / width);
        for (unsigned i = a.first; i <= a.last; ++i) {
          if (i < r.first || i > r.last) {
            assert((invalid & cpu & ~denied) & (uint64_t(1) << (i & 63)));
          }
        }
        w.Invalidate(block, UINT64_MAX, UINT64_MAX, true);
        assert(w.Arm(r, 0, yes) == r);
      }
    }
  }
  w.Begin(8);
  w.Invalidate(0, UINT64_MAX, UINT64_MAX, false);
  const Watch::Range ready{56, 63};
  assert(w.Arm({58, 60}, 0, yes) == ready);
  assert(w.Arm({61, 63}, 0, yes).first == 61);
  w.Invalidate(0, UINT64_MAX, UINT64_MAX, false);
  auto s = w.Take();
  assert(s.groups == 1 && s.pages == 5 && s.used == 3 && s.revoked == 2);
  w.Begin(8);
  assert(w.Arm({60, 61}, 0, yes).first == 60);
  std::puts("PASS 180000 randomized watch requests, invalidation and consumption");
}
