// Standalone C++20 test, with assertions enabled. Run with ASan/UBSan and TSan.
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <random>
#include <thread>

#include "xenia/gpu/draw_stream.h"
#include "xenia/gpu/shared_page_validity.h"

using namespace xe::gpu;

int main() {
  std::mt19937_64 rng(407);
  std::array<uint32_t, 32> words;
  std::array<uint8_t, 132> raw;
  for (uint32_t pass = 0; pass < 16000; ++pass) {
    uint32_t offset = pass % 4;
    auto bytes = raw.data() + offset;
    uint32_t count = 1 + uint32_t(rng() % 32);
    for (uint32_t j = 0; j < count; ++j) {
      words[j] = uint32_t(rng());
      for (uint32_t b = 0; b < 4; ++b)
        bytes[4 * j + b] = uint8_t(words[j] >> (24 - 8 * b));
    }
    assert(RepeatedShaderWords(words.data(), bytes, count));
    for (uint32_t j = 0; j < 4 * count; ++j) {
      uint8_t change = uint8_t(1u << ((pass + j) % 8));
      bytes[j] ^= change;
      assert(!RepeatedShaderWords(words.data(), bytes, count));
      bytes[j] ^= change;
    }
    assert(!RepeatedShaderWords(words.data(), bytes, 0));
    assert(!RepeatedShaderWords(words.data(), bytes, 33));
  }
  for (uint32_t i = 0; i < 200000; ++i) {
    uint64_t valid[4] = {rng(), rng(), rng(), rng()};
    if (i % 4 == 0) for (auto& v : valid) v = UINT64_MAX;
    const uint32_t first = uint32_t(rng() % 256);
    const uint32_t last = uint32_t(rng() % 256);
    bool expected = first <= last && (first >> 6) == (last >> 6);
    for (uint32_t p = first; expected && p <= last; ++p) {
      expected = ((valid[p >> 6] >> (p & 63)) & 1) != 0;
    }
    assert(ResidentInOneWord(valid, first, last) == expected);
    bool covered = first <= last;
    for (uint32_t p = first; covered && p <= last; ++p) {
      covered = ((valid[p >> 6] >> (p & 63)) & 1) != 0;
    }
    assert(SharedPageValidity::CoversSpan(valid, first, last) == covered);
    // Also test single missing interior / endpoint pages.
    for (auto& v : valid) v = UINT64_MAX;
    uint32_t missing = uint32_t(rng() % 256);
    valid[missing / 64] &= ~(uint64_t(1) << (missing % 64));
    assert(SharedPageValidity::CoversSpan(valid, first, last) ==
           (first <= last && (missing < first || missing > last)));
  }

  PageReadEpoch epoch;
  uint64_t pages[2] = {UINT64_MAX, 0};
  uint64_t before = epoch.Start();
  {
    PageReadEpoch::Change outer(epoch);
    assert(!epoch.Unchanged(before));
    {
      PageReadEpoch::Change inner(epoch);
      assert(!epoch.Unchanged(epoch.Start()));
    }
    assert(!epoch.Unchanged(epoch.Start()));
  }
  assert(!epoch.Unchanged(before) && epoch.Unchanged(epoch.Start()));

  // Only one of the two buffers is ever valid in a committed snapshot.
  std::atomic<bool> go{false};
  std::thread writer([&]() {
    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
    for (uint32_t i = 0; i < 250000; ++i) {
      PageReadEpoch::Change change(epoch);
      SharedPageValidity::StoreLocked(pages[(i + 1) & 1], UINT64_MAX);
      SharedPageValidity::StoreLocked(pages[i & 1], 0);
    }
  });
  go.store(true, std::memory_order_release);
  for (uint32_t i = 0; i < 300000; ++i) {
    uint64_t stamp = epoch.Start();
    uint64_t a = SharedPageValidity::Load(pages[0]);
    uint64_t b = SharedPageValidity::Load(pages[1]);
    bool both = SharedPageValidity::CoversSpan(pages, 0, 127);
    if (epoch.Unchanged(stamp)) {
      assert(!both);
      assert((a ^ b) == UINT64_MAX);
    }
  }
  writer.join();
  assert(epoch.Unchanged(epoch.Start()));
  std::puts("PASS 16000 shader packets, 200000 sparse masks, "
            "300000 concurrent batch probes");
}
