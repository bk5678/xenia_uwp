// Released under the BSD license in LICENSE.
#include "xenia/gpu/geometry_batch.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>

using xe::gpu::GeometryBatch;
using xe::gpu::GeometryGaps;
using xe::gpu::GeometryPolicy;
using xe::gpu::GeometryUpload;
using Span = GeometryUpload::Span;

static uint64_t Bits(uint32_t low, uint32_t high) {
  assert(low <= high && (low >> 6) == (high >> 6));
  return (UINT64_MAX << (low & 63)) & (UINT64_MAX >> (63 - (high & 63)));
}

static void Train(GeometryUpload& plan, uint32_t base) {
  plan.Reset();
  for (int lap = 0; lap < 3; ++lap) {
    plan.Begin(true);
    for (uint32_t j = 0; j < 64; ++j)
      plan.ObserveChecked(base + j, base + j);
  }
  plan.Begin(true);
  plan.Invalidate(base, base + 63, UINT64_MAX, false);
  for (uint32_t j = 0; j < 64; j += 16)
    plan.ObserveChecked(base + j, base + j);
}

int main() {
  for (unsigned flags = 0; flags < 16; ++flags) {
    const auto p = GeometryPolicy::Resolve(flags & 1, flags & 2, flags & 4,
                                            flags & 8);
    assert(p.compare == ((flags & 11) == 11));
    assert(p.reuse == ((flags & 3) == 3 && (flags & 12)));
    assert(p.resume == ((flags & 7) == 7));
  }
  static_assert(GeometryPolicy::Resolve(true, true, true, false).reuse);
  auto planner = std::make_unique<GeometryUpload>();
  auto& h = *planner;
  // Count the whole multi-page request when testing the four-page minimum.
  for (uint32_t a = 0; a < 64; a += 16) {
    h.Reset();
    h.Begin(true);
    h.Observe(a, a + 3);
    h.Begin(true);
    h.Observe(a, a + 2);
    h.Invalidate(a, a + 3, UINT64_MAX, false);
    assert((h.Plan({a, a + 2}, 0, 0) == Span{a, a + 3}));
    assert((h.Plan({a, a + 2}, 0, Bits(a + 3, a + 3)) ==
            Span{a, a + 2}));
  }

  GeometryBatch batch;
  const auto none = [](uint32_t) { return uint64_t(0); };
  const auto yes = [](uint32_t, uint32_t) { return true; };
  const auto no = [](uint32_t, uint32_t) { return false; };
  for (uint32_t base : {0u, 64u, 65472u, 131008u}) {
    Train(h, base);
    GeometryGaps gaps;
    gaps.count = gaps.pages = 3;
    gaps.spans[0] = {base + 2, 1};
    gaps.spans[1] = {base + 5, 1};
    gaps.spans[2] = {base + 13, 1};
    auto denied = gaps;
    batch.Expand(denied, h, none, none, no);
    assert(!batch.extra && !batch.groups && batch.refused == 3);
    for (unsigned j = 0; j < 3; ++j) assert(denied.spans[j] == gaps.spans[j]);
    batch.Expand(gaps, h, none, none, yes);
    assert(batch.joined == 2 && gaps.count == 1 && gaps.pages == 16);
    assert(batch.extra == 13 && batch.groups == 3);
    assert(gaps.spans[0].first == base && gaps.spans[0].second == 16);
    batch.Commit(h);
    h.Invalidate(base + 2, base + 2, UINT64_MAX, false);
    assert((h.Plan({base, base}, 0, 0) == Span{base, base}));
    h.Invalidate(base, base + 63, UINT64_MAX, true);
    assert((h.Plan({base, base}, 0, 0) == Span{base, base}));
    // Cross-word requests must not merge across a live page, even at 512 MB.
    auto second = (base == 0 ? 64u : base);
    Train(h, second);
    gaps.count = gaps.pages = 2;
    gaps.spans[0] = {second - 2, 1};
    gaps.spans[1] = {second + 1, 1};
    batch.Expand(gaps, h, none, none, yes);
    assert(gaps.pages == 2 && gaps.count == 2 && !batch.extra);
  }

  std::mt19937_64 rng(88);
  uint32_t explored = 0, merged = 0, extra = 0, rejected = 0;
  for (uint32_t word = 0; word < 2048; ++word) {
    const uint32_t base = word * 64;
    Train(h, base);
    for (unsigned trial = 0; trial < 96; ++trial) {
      const uint64_t valid = rng() & rng() & rng();
      const uint64_t gpu = rng() & rng() & rng() & rng();
      const uint64_t outside = rng() & rng() & rng() & rng();
      const uint64_t denied = rng() & rng() & rng() & rng();
      const uint32_t count = 2 + uint32_t(rng() % 4);
      uint32_t offsets[5], sizes[5];
      uint64_t demand = 0;
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t start = uint32_t(rng() % 64);
        uint32_t end = std::min(63u, start + uint32_t(rng() % 4));
        offsets[i] = (base + start) * 1024 + uint32_t(rng() % 700);
        sizes[i] = (base + end + 1) * 1024 - offsets[i];
        demand |= Bits(start, end);
      }
      auto resident = [&](uint32_t a, uint32_t b) {
        return !(Bits(a, b) & outside);
      };
      auto readable = [&](uint32_t a, uint32_t b) {
        return !(Bits(a, b) & (denied | gpu));
      };
      auto live = [&](uint32_t w) { assert(w == word); return valid; };
      GeometryGaps exact;
      if (!exact.Plan(offsets, sizes, count, resident, live, readable))
        continue;
      const auto required = demand & ~valid;
      assert(std::popcount(required) == int(exact.pages));
      const uint32_t n = exact.count;
      batch.Expand(exact, h, live, [&](uint32_t) { return gpu; },
                   [&](uint32_t a, uint32_t b) {
                     return resident(a, b) && readable(a, b);
                   });
      uint64_t combined = 0, speculative = 0;
      for (uint32_t i = 0; i < exact.count; ++i) {
        const auto [page, length] = exact.spans[i];
        assert(page >= base && page + length <= base + 64 && length);
        const uint64_t range = Bits(page, page + length - 1);
        assert(!(combined & range));
        combined |= range;
        if (i) assert(page > exact.spans[i - 1].first + exact.spans[i - 1].second);
      }
      for (uint32_t i = 0; i < batch.groups; ++i) {
        auto [a, b] = batch.extensions[i];
        assert(b.first <= a.first && b.last >= a.last && b != a);
        assert((b.first >> 4) == (b.last >> 4));
        const auto add = Bits(b.first, b.last) & ~Bits(a.first, a.last);
        assert(!(add & (required | speculative)));
        speculative |= add;
      }
      assert((required | speculative) == combined);
      assert(!(combined & (valid | outside | denied | gpu)));
      assert(int(exact.pages) == std::popcount(combined) && exact.pages <= 16);
      assert(int(batch.extra) == std::popcount(speculative));
      assert(exact.count + batch.joined == n);
      ++explored;
      extra += batch.extra;
      merged += batch.joined;
      rejected += batch.refused;
    }
  }
  assert(explored > 10000 && merged && extra && rejected);
  std::printf("PASS geometry lock policy, same-frame writes, 196608 sets, "
              "eligible=%u merged=%u extra=%u rejected=%u\n",
              explored, merged, extra, rejected);
}
