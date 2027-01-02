// Released under the BSD license in LICENSE.
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>
#include "xenia/gpu/geometry_upload.h"

using U = xe::gpu::GeometryUpload;
static uint64_t Mask(uint32_t first, uint32_t last) {
  return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
}

int main() {
  auto u = std::make_unique<U>();
  for (bool extend : {false, true}) {
    u->Reset();
    u->Begin(true, extend);
    u->Observe(0, 46);
    u->Begin(true, extend);
    u->Observe(3, 11);
    u->Invalidate(0, 15, 0xFFFF, false);
    auto span = u->Plan({3, 11}, 0, 0);
    if (!extend) assert((span == U::Span{3, 11}));
    if (extend) assert((span == U::Span{3, 15}));
    // Do not speculate across valid, device-written or unrevoked pages.
    assert((u->Plan({3, 11}, 1u << 2, 1u << 12) == U::Span{3, 11}));
    u->Invalidate(0, 15, 0xFFFF, true);
    assert((u->Plan({3, 11}, 0, 0) == U::Span{3, 11}));
  }
  std::mt19937 rng(99179);
  uint32_t expanded = 0;
  for (uint32_t round = 0; round < 3000; ++round) {
    const uint32_t base = 64 * (rng() % 2048);
    const uint32_t a = base + rng() % 64;
    const uint32_t b = std::min(base + 63, a + uint32_t(rng() % 12));
    for (int i = 0; i < 2; ++i) {
      u->Begin(true, true);
      u->Observe(base, base + 15);
      u->Observe(base + 16, base + 31);
      u->Observe(base + 32, base + 47);
      u->Observe(base + 48, base + 63);
    }
    u->Begin(true, true);
    u->Observe(a, b);
    const uint64_t demand = Mask(a, b);
    const auto noise = [&]() { return uint64_t(rng()) | (uint64_t(rng()) << 32); };
    const uint64_t valid = noise() & noise() & ~demand;
    const uint64_t gpu = noise() & noise() & ~demand;
    const uint64_t revoked = noise() | demand;
    u->Invalidate(base, base + 63, revoked, false);
    auto span = u->Plan({a, b}, valid, gpu);
    assert(span.first <= a && span.last >= b);
    if ((a >> 4) != (b >> 4)) {
      assert((span == U::Span{a, b}));
    } else {
      assert((span.first >> 4) == (a >> 4) && (span.last >> 4) == (b >> 4));
      assert(!(Mask(span.first, span.last) & (valid | gpu | ~revoked)));
    }
    if (span.first != a || span.last != b) {
      ++expanded;
      u->Commit({a, b}, span);
      u->Invalidate(span.first, span.last, UINT64_MAX, false);
      assert((u->Plan({a, b}, valid, gpu) == U::Span{a,b}));
    }
  }
  assert(expanded > 400);
  std::printf("PASS 3000 moving windows, %u groups, all ownership checks\n", expanded);
}
