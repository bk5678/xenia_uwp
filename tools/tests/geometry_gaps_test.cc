// Copyright 2027. Released under the BSD license in LICENSE.
#include "xenia/gpu/geometry_gaps.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using Gaps = xe::gpu::GeometryGaps;
int main() {
  std::array<uint64_t, Gaps::kPages / 64> valid;
  valid.fill(~uint64_t(0));
  uint32_t offsets[6] = {}, sizes[6] = {};
  Gaps plan;
  auto yes = [](uint32_t, uint32_t) { return true; };
  auto read = [&](uint32_t block) { assert(block < valid.size()); return valid[block]; };
  auto attempt = [&](uint32_t n) {
    return plan.Plan(offsets, sizes, n, yes, read, yes);
  };
  for (uint32_t n = 0; n <= 6; ++n) assert(!attempt(n));
  sizes[0] = sizes[1] = 1;
  offsets[1] = Gaps::kPages * 1024 - 1;
  assert(attempt(2) && !plan.count);
  sizes[1] = 2;
  assert(!attempt(2));
  offsets[1] += 1;
  sizes[1] = 1;
  assert(!attempt(2));
  offsets[1] = UINT32_MAX;
  assert(!attempt(2));
  offsets[1] = 0;
  sizes[1] = UINT32_MAX;
  assert(!attempt(2));
  sizes[1] = 2048 * 1024;
  assert(attempt(2));
  sizes[1]++;
  assert(!attempt(2));
  sizes[1] = 64 * 1024;
  valid[0] = 0;
  assert(!attempt(2));
  sizes[1] = 16 * 1024;
  assert(attempt(2) && plan.pages == 16 && plan.count == 1);
  sizes[1]++;
  assert(!attempt(2));
  sizes[1] = 16 * 1024;
  valid[0] = 0x5555;
  assert(!attempt(2));
  valid[0] = 0;
  auto no = [](uint32_t, uint32_t) { return false; };
  assert(!plan.Plan(offsets, sizes, 2, no, read, yes));
  assert(!plan.Plan(offsets, sizes, 2, yes, read, no));
  valid[0] = UINT64_MAX;
  std::mt19937 gen(0x85001);
  unsigned pass = 0, refused = 0, unions = 0;
  for (unsigned test = 0; test < 180000; ++test) {
    const unsigned n = 2 + gen() % 4;
    const uint32_t page = (gen() % (Gaps::kPages / 64 - 3)) * 64;
    const unsigned mode = test % 7;
    for (uint32_t i = page / 64; i < page / 64 + 3; ++i) {
      uint64_t bits = (uint64_t(gen()) << 32) | gen();
      valid[i] = mode == 0 ? 0 : mode == 1 ? UINT64_MAX :
                 mode < 4 ? bits : bits | (uint64_t(gen()) << 32) | gen();
    }
    std::set<uint32_t> expected;
    unsigned requested = 0;
    for (unsigned i = 0; i < n; ++i) {
      uint32_t begin = (page + 56 + gen() % (mode == 6 ? 7 : 72)) * 1024 + gen() % 1024;
      uint32_t length = 1 + gen() % 19456;
      if (test % 5 == 0 && i == 1) {
        begin = offsets[0]; length = sizes[0];  // index aliases vertex range
      }
      offsets[i] = begin;
      sizes[i] = length;
      for (uint32_t p = begin / 1024; p <= (begin + length - 1) / 1024; ++p) {
        if (!(valid[p / 64] & (uint64_t(1) << (p % 64)))) {
          expected.insert(p);
          ++requested;
        }
      }
    }
    std::vector<Gaps::Span> runs;
    for (auto p : expected) {
      if (!runs.empty() && runs.back().first + runs.back().second == p)
        ++runs.back().second;
      else
        runs.emplace_back(p, 1);
    }
    bool allowed = runs.size() <= Gaps::kRanges && expected.size() <= Gaps::kLimit;
    assert(attempt(n) == allowed);
    if (!allowed) { ++refused; continue; }
    ++pass;
    if (expected.size() < requested) ++unions;
    assert(plan.count == runs.size() && plan.pages == expected.size());
    for (unsigned i = 0; i < plan.count; ++i) assert(plan.spans[i] == runs[i]);
    if (plan.count) {
      auto denied = runs[gen() % runs.size()].first;
      assert(!plan.Plan(offsets, sizes, n, yes, read,
                 [&](uint32_t a, uint32_t b) { return denied < a || denied > b; }));
    }
  }
  assert(pass > 30000 && refused > 30000 && unions > 5000);
  printf("PASS %u accepted, %u refused, %u overlapping batches\n",pass,refused,unions);
}
