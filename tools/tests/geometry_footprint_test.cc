// Released under the BSD license in LICENSE.
#include "xenia/gpu/geometry_footprint.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <memory>
#include <random>

using namespace xe::gpu;
using Proof = GeometryFootprint;

struct Batch {
  uint32_t offsets[8]{}, lengths[8]{};
  uint32_t count = 2;
};
struct Fixture {
  std::array<uint64_t, 2048> valid{};
  std::array<uint64_t, 32> sparse{};
  uint32_t page_bits = 12, sparse_bits = UINT32_MAX;
  GeometryUpload history;
  Proof proof;
  Proof::Counts stats;
  PageReadEpoch epoch;
  Fixture() {
    valid.fill(UINT64_MAX);
    sparse.fill(UINT64_MAX);
    Begin();
  }
  void Begin() {
    proof.Begin(true);
    history.Begin(true);
  }

  // Unmodified residency conditions, including the bounds checks before
  // converting dwords to byte offsets. Also used for cold streams.
  bool Original(const Batch& b) {
    for (uint32_t i = 0; i < b.count; ++i) {
      const uint32_t addr = b.offsets[i], length = b.lengths[i];
      if (!length || addr >= Proof::kWords || length > Proof::kWords - addr)
        return false;
      const uint32_t first = (addr * 4) >> page_bits;
      const uint32_t last = (addr * 4 + length * 4 - 1) >> page_bits;
      if (last - first >= 2048) return false;
      if (sparse_bits != UINT32_MAX &&
          !ResidentInOneWord(sparse.data(), (first << page_bits) >> sparse_bits,
                             (last << page_bits) >> sparse_bits)) return false;
      history.Observe(first, last);
      if (!SharedPageValidity::CoversSpan(valid.data(), first, last))
        return false;
    }
    return true;
  }
  template <bool Reuse>
#ifdef _MSC_VER
  __declspec(noinline)
#else
  __attribute__((noinline))
#endif
  bool Run(const Batch& b) {
    const uint64_t e = epoch.Start();
    if ((e & 1) || b.count < 2 || b.count > 8) return false;
    bool ok;
    if (Reuse && proof.enabled()) {
      ok = proof.Validate(b.offsets, b.lengths, b.count, e, valid.data(),
                          history, stats, sparse.data(), sparse_bits);
    } else {
      ok = Original(b);
    }
    return ok && epoch.Unchanged(e);
  }
};

void Compare(uint32_t sparse_bits) {
  auto a = std::make_unique<Fixture>();
  auto b = std::make_unique<Fixture>();
  a->sparse_bits = b->sparse_bits = sparse_bits;
  auto check = [&](const Batch& data) {
    const bool result = a->Run<false>(data);
    assert(result == b->Run<true>(data));
    return result;
  };
  Batch x{{0, Proof::kWords - 1}, {1, 1}};
  assert(check(x));
  x.offsets[0] = 1022;
  x.lengths[0] = 2;
  assert(check(x) && b->stats.reused == 2);
  x.lengths[0] = 0;
  assert(!check(x));
  x.lengths[0] = UINT32_MAX;
  assert(!check(x));
  x.offsets[0] = UINT32_MAX;
  x.lengths[0] = 3;
  assert(!check(x));
  x.offsets[0] = 0;
  x.lengths[1] = 2;
  assert(!check(x));
  x.lengths[1] = 1;
  assert(check(x));
  const auto start = b->epoch.Start();
  {
    PageReadEpoch::Change left(a->epoch), right(b->epoch);
    PageReadEpoch::Change nested(b->epoch);
    a->valid[0] = b->valid[0] = ~uint64_t(1);
    assert(!check(x));
  }
  assert(!b->epoch.Unchanged(start) && !check(x));
  {
    PageReadEpoch::Change left(a->epoch), right(b->epoch);
    a->valid[0] = b->valid[0] = UINT64_MAX;
  }
  assert(check(x));
  b->Begin();
  const auto before = b->stats.reused;
  assert(check(x) && b->stats.reused == before);
  x.lengths[0] = 2048 * 1024 + 1;
  assert(!check(x));
  x.lengths[0] = 1;
  std::mt19937 rand(7143);
  for (uint32_t n = 0; n < 160000; ++n) {
    if (n % 63 == 0) {
      a->Begin();
      b->Begin();
      // Exercise misses and partial snapshots without relying on backoff.
      b->proof.Begin(false);
      b->proof.Begin(true);
    }
    if (n % 13 == 0) {
      PageReadEpoch::Change left(a->epoch), right(b->epoch);
      const auto p = (x.offsets[0] >> 10) & 131071;
      a->valid[p >> 6] ^= uint64_t(1) << (p & 63);
      b->valid[p >> 6] = a->valid[p >> 6];
      if (n % 39 == 0) {
        const auto i = rand() % a->sparse.size();
        a->sparse[i] ^= uint64_t(1) << (rand() & 63);
        b->sparse[i] = a->sparse[i];
      }
    }
    x.count = 2 + rand() % 7;
    const auto i = rand() % x.count;
    switch (rand() % 8) {
      case 0:
        x.offsets[i] = rand();
        x.lengths[i] = rand();
        break;
      case 1:
        x.offsets[i] = (rand() % 131072) << 10;
        x.lengths[i] = 1 + rand() % (120 * 1024);
        break;
      case 2:
        x.offsets[i] += (rand() % 13) - 6;
        x.lengths[i] = rand() % 85;
        break;
      default:
        x.offsets[i] = rand() % Proof::kWords;
        x.lengths[i] = 1 + rand() % 200;
        break;
    }
    if (check(x)) check(x);
  }
  assert(b->stats.reused > 1000);
}

void DemandHistory() {
  auto a = std::make_unique<Fixture>();
  auto b = std::make_unique<Fixture>();
  uint32_t predicted = 0;
  for (uint32_t frame = 0; frame < 96; ++frame) {
    a->Begin();
    b->Begin();
    const uint32_t base = 2048 * (frame / 12);
    for (uint32_t slot = 0; slot < 16; ++slot) {
      const uint32_t page = base + slot;
      Batch data{{page << 10, ((page + 16) << 10) + 200}, {96, 140}};
      for (auto* f : {a.get(), b.get()}) {
        f->history.Invalidate(page, page, UINT64_MAX, false);
      }
      assert(a->Run<false>(data) && b->Run<true>(data));
      data.offsets[0] += 100;
      assert(a->Run<false>(data) && b->Run<true>(data));
      GeometryUpload::Span demand{page, page};
      auto left = a->history.Plan(demand, 0, 0);
      auto right = b->history.Plan(demand, 0, 0);
      assert(left == right);
      if (left != demand) {
        ++predicted;
        a->history.Commit(demand, left);
        b->history.Commit(demand, right);
      }
    }
  }
  assert(predicted > 0);
}

void MovingIndex(uint32_t sparse_bits) {
  auto a = std::make_unique<Fixture>();
  auto b = std::make_unique<Fixture>();
  a->sparse_bits = b->sparse_bits = sparse_bits;
  auto check = [&](const Batch& v) {
    bool expected = a->Run<false>(v);
    if (b->Run<true>(v) != expected) std::abort();
    return expected;
  };
  constexpr uint32_t first = 8192;
  for (uint32_t frame = 0; frame < 40; ++frame) {
    a->Begin();
    b->Begin();
    Batch x{{0, first << 10, (first + 10) << 10}, {4, 2048u << 10, 512},3};
    // First obtain a wide proof. Narrow requests must preserve the
    // actual split-page history used by the upload predictor.
    assert(check(x));
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t page = first + i;
      x.offsets[0] = (i + 1) << 10;
      x.offsets[1] = page << 10;
      x.lengths[1] = 120;
      for (auto* f : {a.get(), b.get()}) {
        f->history.Invalidate(page, page, UINT64_MAX, false);
      }
      assert(check(x));
      GeometryUpload::Span demand{page, page};
      auto left = a->history.Plan(demand, 0, 0);
      auto right = b->history.Plan(demand, 0, 0);
      if (!(left == right)) std::abort();
    }
    // A failed replacement must not overwrite the last valid slot.
    for (auto bad : {0u, UINT32_MAX, Proof::kWords}) {
      x.lengths[0] = bad;
      assert(!check(x));
    }
    x.lengths[0] = 3;
    assert(check(x));
    // Change a vertex page under a new generation. No index change
    // should let the draw inherit the previously validated wide stream.
    for (bool restore : {false,true}) {
      for (auto* f : {a.get(), b.get()}) {
        PageReadEpoch::Change revoke(f->epoch);
        f->valid[first >> 6] ^= uint64_t(1) << 15;
      }
      if (check(x) != restore) std::abort();
    }
  }
  assert(b->stats.wide_hits == 40 * 17);
  assert(b->stats.moving_indices == 40 * 16);
  assert(!b->stats.bypassed);

  // Simulate an incoming index failure without a preceding proof of its
  // pages. A revoked bit in an otherwise unchanged epoch must be read.
  Batch x{{1, first << 10}, {5,20}};
  b->Begin();
  a->Begin();
  a->valid[23] = b->valid[23] = 0;
  assert(check(x));
  x.offsets[0] = 23u << 16;
  assert(!check(x));
  x.offsets[0] = 19;
  assert(check(x));
  if (sparse_bits != UINT32_MAX) {
    a->sparse[0] = b->sparse[0] = ~uint64_t(2);
    x.offsets[0] = 1u << (sparse_bits - 2);
    assert(!check(x));
  }
}

void Backoff() {
  auto fixture = std::make_unique<Fixture>();
  Batch x{{0, 4096}, {8, 8}};
  for (int i = 0; i < 128; ++i) {
    assert(fixture->Run<true>(x));
    for (auto& offset : x.offsets) offset += 1024;
  }
  assert(!fixture->proof.active() && fixture->stats.bypassed == 1);
  for (int i = 0; i < 8; ++i) fixture->Begin();
  assert(fixture->proof.active());
}

template <bool Reuse>
double Measure(const std::array<Batch, 1024>& data) {
  auto fixture = std::make_unique<Fixture>();
  const auto t = std::chrono::steady_clock::now();
  uint32_t accepted = 0;
  for (int pass = 0; pass < 768; ++pass) {
    fixture->Begin();
    for (const auto& b : data) accepted += fixture->Run<Reuse>(b);
  }
  const double ns = std::chrono::duration<double, std::nano>(
      std::chrono::steady_clock::now() - t).count();
  if (accepted != 768 * data.size()) std::abort();
  return ns / accepted;
}

int main(int argc, char**) {
  Compare(UINT32_MAX);
  Compare(18);
  Compare(22);
  DemandHistory();
  MovingIndex(UINT32_MAX);
  MovingIndex(18);
  MovingIndex(22);
  std::puts("PASS moving index and wide vertex proofs, three heap layouts");
  Backoff();
  std::puts("geometry footprints: 480000 batches plus revocation and backoff OK");
  if (argc < 2) return 0;
  for (unsigned kind : {0u,1u,2u}) {
    for (uint32_t stride : {0u, 32u, 512u, 1024u}) {
      auto batches = std::make_unique<std::array<Batch, 1024>>();
      for (uint32_t i = 0; i < batches->size(); ++i) {
        uint32_t next = kind ? 0 : stride * i;
        (*batches)[i] = Batch{{stride*i, 4000000+next, 8000000+next},
                             {54, kind == 2 ? 1048576u : 880u, 64}, 3};
      }
      std::array<double, 7> old_ns, new_ns;
      for (size_t i = 0; i < old_ns.size(); ++i) {
        if (i % 2 == 0) {
          old_ns[i] = Measure<false>(*batches);
          new_ns[i] = Measure<true>(*batches);
        } else {
          new_ns[i] = Measure<true>(*batches);
          old_ns[i] = Measure<false>(*batches);
        }
      }
      std::sort(old_ns.begin(), old_ns.end());
      std::sort(new_ns.begin(), new_ns.end());
      std::printf("footprint kind=%u stride=%u original=%.2f reuse=%.2f ns\n",
                  kind, stride, old_ns[3], new_ns[3]);
    }
  }
}
