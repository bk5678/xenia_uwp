// Standalone C++20 checks. No GPU or guest image required.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <random>

#include "xenia/gpu/draw_stream.h"
#include "xenia/gpu/geometry_upload.h"
#include "xenia/gpu/shared_page_validity.h"

using Plan = xe::gpu::GeometryUpload;
using Span = Plan::Span;

static void Train(Plan& plan, uint32_t base) {
  for (int i = 0; i < 3; ++i) {
    plan.Begin(true);
    for (uint32_t p = base; p < base + 16; ++p) plan.Observe(p, p);
  }
  plan.Begin(true);
  plan.Observe(base, base);
  plan.Invalidate(base, base + 15, UINT64_MAX, false);
}

static void CheckRevokedPairs() {
  Plan p;
  for (uint32_t base : {0u, 16u, 32u, 48u, 131056u}) {
    for (unsigned n = 2; n <= 3; ++n) {
      for (unsigned i = 0; i + n <= 16; ++i) {
        p.Reset();
        const uint32_t at = base + i;
        const Span head{at, at}, expected{at, at + n - 1};
        const uint64_t missing = ((uint64_t(1) << n) - 1) << (at & 63);
        for (int frame = 0; frame < 4; ++frame) {
          p.Begin(true);
          p.Invalidate(at, at + n - 1, UINT64_MAX, false);
          p.Observe(at, at);
          const auto span = p.Plan(head, ~missing, 0);
          assert(span == (frame < 3 ? head : expected));
          for (uint32_t k = 0; k < 16; ++k) {
            p.Observe(base + k, base + k);
          }
        }
        const uint64_t blocker = uint64_t(1) << ((at + 1) & 63);
        assert(p.Plan(head, ~missing | blocker, 0) == head);
        assert(p.Plan(head, ~missing, blocker) == head);
        p.Commit(head, expected);
        p.Invalidate(at, at + n - 1, UINT64_MAX, false);
        assert(p.Plan(head, ~missing, 0) == head);
        p.Invalidate(at, at + n - 1, UINT64_MAX, true);
        assert(p.Plan(head, ~missing, 0) == head);
      }
    }
  }
  std::puts("PASS short revoked ranges inside stable geometry sectors");
}

static void ChangingTails() {
  Plan p;
  std::mt19937_64 rng(412);
  using U = uint64_t;
  auto mask = [](uint32_t first, uint32_t last) {
    return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  };
  unsigned extended = 0;
  for (uint32_t i = 0; i < 131072; ++i) {
    const uint32_t a = (i % 8192) * 16;
    const uint32_t end = a + 15;
    const uint32_t length = 3 + (i / 8192) % 12;
    const uint32_t last = a + length - 1;
    const bool reverse = (i / 8192) & 1;
    const uint32_t first = reverse ? end - length + 1 : a;
    const uint32_t bottom = reverse ? end : last;
    for (uint32_t j : {1u, 2u, 0u}) {
      p.Begin(true);
      const uint32_t lo = first - (reverse ? j : 0u);
      const uint32_t hi = bottom + (reverse ? 0u : j);
      p.Observe(lo, lo);
      p.Observe(lo + 1, hi);
    }
    const U live = mask(first, bottom);
    p.Invalidate(a, end, live, false);
    const uint32_t age = i % 5;
    for (uint32_t j = 0; j < age; ++j) p.Begin(true);
    const uint32_t cut = first + uint32_t(rng() % (length - 1));
    const Span head = reverse ? Span{cut + 1, bottom} : Span{first, cut};
    p.Observe(head.first, head.last);
    const Span full{first, bottom};
    if (age && age < 5u) {
      const auto actual = p.Plan(head, 0, 0);
      assert(actual == full);
      ++extended;
    }
    const U bad = rng(), gpu = rng();
    const auto trial = p.Plan(head, bad, gpu);
    assert(trial.first >= a && trial.last <= end &&
           trial.first <= head.first && trial.last >= head.last);
    if (trial != head) {
      assert(!(mask(trial.first, trial.last) & (~live | bad | gpu)));
    }
    p.Invalidate(first, bottom, live, true);
    assert(p.Plan(head, 0, 0) == head);
    assert(p.Plan({a + 14, a + 16}, 0, 0) == (Span{a + 14, a + 16}));
  }
  assert(extended == 104857);
  std::puts("PASS 131072 changing geometry tails, rotating producers and ownership");
}

static void CheckVertexSpans() {
  using namespace xe::gpu;
  PageReadEpoch pages;
  VertexSpanCache ranges;
  const uint64_t stamp = pages.Start();
  assert(!ranges.Available(stamp));
  for (uint32_t i = 0; i < VertexSpanCache::kMax; ++i) {
    ranges.Record(i, 131064 + i, 131071);
  }
  ranges.Publish(stamp, VertexSpanCache::kMax, false);
  assert(ranges.Available(stamp) == VertexSpanCache::kMax);
  for (uint32_t i = 0; i < VertexSpanCache::kMax; ++i) {
    assert(ranges.Same(i, 131064 + i, 131071));
    assert(!ranges.Same(i, 131063 + i, 131071));
    assert(!ranges.Same(i, 131064 + i, 131070));
  }
  {
    PageReadEpoch::Change outer(pages);
    assert(!ranges.Available(pages.Start()));
    PageReadEpoch::Change inner(pages);
    assert(!pages.Unchanged(stamp));
  }
  assert(!ranges.Available(pages.Start()));
  ranges.Record(0, 0, 0);
  ranges.Record(1, 1, 2);
  ranges.Publish(pages.Start(), 2, true);
  assert(ranges.Available(pages.Start()) == 2);
  ranges.Discard();
  assert(!ranges.Available(pages.Start()));
  for (int i = 0; i < 16; ++i) {
    assert(ranges.TryReuse());
    ranges.Publish(pages.Start(), 2, false);
  }
  assert(!ranges.TryReuse());
  ranges.Reset();
  assert(ranges.TryReuse() && !ranges.Available(pages.Start()));

  // Compare all end positions across partial, full and interior words
  // with a simple per-page reference. Include both allocation edges.
  std::mt19937_64 rng(731);
  alignas(64) uint64_t valid[4] = {};
  for (uint32_t i = 0; i < 262144; ++i) {
    for (auto& word : valid) {
      SharedPageValidity::StoreLocked(
          word, i % 4 == 0 ? UINT64_MAX : UINT64_MAX ^ (uint64_t(1) << (rng() & 63)));
    }
    const uint32_t a = i & 255, b = (i >> 8) & 255;
    bool expected = a <= b;
    for (uint32_t p = a; expected && p <= b; ++p) {
      expected = (valid[p >> 6] & (uint64_t(1) << (p & 63))) != 0;
    }
    assert(SharedPageValidity::CoversSpan(valid, a, b) == expected);
  }
  std::puts("PASS vertex span epochs, invalidations, streaming and 262144 page intervals");
}

static void CheckRepeatedDemand() {
  Plan p;
  constexpr Span head{48, 48};
  for (int frame = 0; frame < 512; ++frame) {
    p.Begin(true);
    p.Invalidate(48, 63, UINT64_MAX, false);
    if (frame < 128) {
      for (int i = 0; i < 30; ++i) p.Observe(48, 63);
      assert(p.Plan({48, 62}, 0, 0) == (Span{48, 62}));
      continue;
    }
    for (int i = 0; i < 30; ++i) p.Observe(48, 48);
    const auto trial = p.Plan(head, 0, 0);
    if (frame >= 132) assert(trial == (Span{48, 63}));
    if (trial != head) p.Commit(head, trial);
    p.Observe(49, 63);
    assert(p.Plan(head, 1ull << 49, 0) == head);
  }
}

int main() {
  CheckVertexSpans();
  CheckRepeatedDemand();
  ChangingTails();
  CheckRevokedPairs();
  Plan p;
  std::mt19937_64 rng(83);
  for (unsigned tile = 0; tile < 8192; ++tile) {
    const unsigned base = tile * 16;
    Train(p, base);
    const Span full{base, base + 15};
    for (uint32_t lane = 0; lane < 16; ++lane) {
      const Span one{base + lane, base + lane};
      assert(p.Plan(one, 0, 0) == full);
      for (int j = 0; j < 7; ++j) {
        const uint64_t valid = rng(), gpu = rng();
        const auto span = p.Plan(one, valid, gpu);
        assert(span.first <= one.first && span.last >= one.last);
        assert(span.first >= base && span.last <= base + 15);
        if (span == one) continue;
        for (unsigned a = span.first; a <= span.last; ++a) {
          assert(!((valid | gpu) & (uint64_t(1) << (a & 63))));
        }
      }
    }
    Span start{base, base};
    p.Commit(start, full);
    p.Invalidate(base, base + 15, UINT64_MAX, false);
    assert(p.Plan(start, 0, 0) == start);
    p.Invalidate(base, base, 0, true);
    assert(p.Plan(start, 0, 0) == start);
    Span crossing{base+15,base+16};
    assert(p.Plan(crossing, 0, 0) == crossing);
  }
  p.Begin(false);
  const Span one{4, 4};
  assert(p.Plan(one, 0, 0) == one);
  for (int i = 0; i < 10; ++i) {
    p.Begin(true);
    p.Observe(4, 6);
    p.Invalidate(0, 15, UINT64_MAX, false);
    assert(p.Plan(one, 0, 0) == one);
  }
  Train(p, 0);
  p.Invalidate(9, 9, UINT64_MAX, true);
  assert(p.Plan(one, 0, 0) == one);
  Train(p, 0);
  p.Begin(true);
  p.Begin(true);
  p.Observe(4, 4);
  assert(p.Plan(one, 0, 0) == one);
  p.Reset();
  assert(p.Plan(one, 0, 0) == one);
  // A short rotating sector is usable with only one recent visit, but
  // areas that were never read, GPU owned, valid or not revoked are excluded.
  p.Begin(true);
  p.Observe(0, 7);
  p.Begin(true);
  p.Invalidate(0, 15, 0x7F, false);
  p.Observe(4, 4);
  const Span seven{0, 6};
  const Span middle{3, 6};
  assert(p.Plan(one, 0, 0) == seven);
  assert(p.Plan(one, 4, 0) == middle);
  assert(p.Plan(one, 0, 4) == middle);
  assert(p.Plan(one, 0, 36) == one);
  assert(p.Plan(one, 16, 0) == one);
  p.Commit(one, seven);
  // A camera change wasted the entire speculative batch. Back off, even
  // when the smaller sector has four consecutive candidates again.
  p.Begin(true);
  p.Observe(4, 7);
  p.Begin(true);
  p.Observe(4, 4);
  p.Invalidate(0, 15, UINT64_MAX, false);
  assert(p.Plan(one, 0, 0) == one);
  for (int i = 0; i < 8; ++i) {
    p.Observe(4, 7);
    p.Begin(true);
    p.Observe(4, 4);
    p.Invalidate(0, 15, UINT64_MAX, false);
  }
  const Span small{4, 7};
  assert(p.Plan(one, 0, 0) == small);
  p.Commit(one, small);
  p.Invalidate(2, 3, UINT64_MAX, false);
  assert(p.Plan(one, 0, 0) == one);
  p.Reset();
  for (unsigned i = 0; i < 8; ++i) {
    const uint32_t base = (i % 4) << 4;
    p.Begin(true);
    p.Observe(base, base);
    p.Invalidate(base, base + 15, UINT64_MAX, false);
    const Span head{base, base}, strip{base, base + 6};
    assert(p.Plan(head, 0, 0) == (i < 4 ? head : strip));
    p.Observe(base + 1, base + 6);
  }
  // Four independently recycled streams sharing one page-validity word.
  p.Reset();
  for (unsigned i = 0; i < 32; ++i) {
    p.Begin(true);
    for (unsigned sector = 0; sector < 4; ++sector) {
      const unsigned a = sector * 16;
      p.Invalidate(a, a + 15, UINT64_MAX, false);
      p.Observe(a, a);
      const Span head{a, a}, strip{a, a + 2};
      const auto batch = p.Plan(head, 0, 0);
      assert(batch == (i < 3 ? head : strip));
      if (batch != head) p.Commit(head, batch);
      p.Observe(a + 1, a + 2);
    }
  }
  // A second write to the actual grouped sector still stops grouping.
  p.Invalidate(16, 31, UINT64_MAX, false);
  const Span left{0, 0}, right{16, 16};
  assert(p.Plan(left, 0, 0) == left);
  assert(p.Plan(right, 0, 0) == right);
  assert(p.Plan(left, 2, 0) == left);
  assert(p.Plan(left, 0, 2) == left);
  p.Invalidate(0, 63, UINT64_MAX, true);
  assert(p.Plan(left, 0, 0) == left);
  std::puts("PASS geometry windows, residency, exclusions and producer conflicts");
}
