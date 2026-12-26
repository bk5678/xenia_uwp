// Standalone C++20 checks. No GPU or guest image required.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <random>

#include "xenia/gpu/geometry_upload.h"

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

int main() {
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
    p.Commit(base);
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
  std::puts("PASS geometry windows, residency, exclusions and producer conflicts");
}
