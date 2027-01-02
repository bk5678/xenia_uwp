/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_BASE_BLOCK_PROFILE_H_
#define XENIA_BASE_BLOCK_PROFILE_H_

#include <array>
#include <atomic>
#include <cstdint>

namespace xe::block_profile {
// Aggregate by HIR operation family, never by game address or data.
// A visit is not a cycle count. Use for selecting optimization candidates,
// then turn the probe off and measure complete frames in the game.
enum Kind : unsigned {
  kOther, kJump, kTest, kReadTest, kRead, kWrite, kCopy, kVector,
  kShuffle, kScalar, kDirect, kIndirect, kExternal, kReturn,
  kBarrier, kClock, kCount
};

constexpr uint32_t kStep = 4195769u;  // ~1/1024, coprime with 2^32.
constexpr unsigned Size(unsigned n) {
  return n <= 2 ? 0 : n <= 5 ? 1 : n <= 12 ? 2 : n <= 32 ? 3 : 4;
}

struct Features {
  uint32_t sources = 0, reads = 0, writes = 0, vectors = 0, fp = 0, math = 0;
  bool shuffle = false, test = false, jump = false;
  Kind special = kOther;
  Kind Classify() const {
    if (special == kBarrier || special == kClock) return special;
    if (shuffle) return kShuffle;
    if (vectors) return kVector;
    if (fp) return kScalar;
    if (special != kOther) return special;
    if (reads && writes) return kCopy;
    if (writes) return kWrite;
    if (reads) return test ? kReadTest : kRead;
    if (test) return kTest;
    if (jump && !math) return kJump;
    return kOther;
  }
};

struct alignas(64) Counter {
  std::atomic<uint32_t> hits{0};
};
static_assert(sizeof(std::atomic<uint32_t>) == 4);
static_assert(std::atomic<uint32_t>::is_always_lock_free);
inline Counter counters[kCount][5];
inline std::atomic<uint32_t>* CountFor(const Features& f) {
  return &counters[f.Classify()][Size(f.sources)].hits;
}

struct Totals {
  std::array<uint64_t,kCount> kinds{};
  std::array<uint64_t,5> sizes{};
  uint64_t total = 0;
};
inline Totals Take() {
  Totals result;
  for (unsigned i = 0; i < kCount; ++i) {
    for (unsigned j = 0; j < 5; ++j) {
      auto count = counters[i][j].hits.exchange(0, std::memory_order_relaxed);
      result.total += count;
      result.kinds[i] += count;
      result.sizes[j] += count;
    }
  }
  return result;
}
}  // namespace xe::block_profile

#endif  // XENIA_BASE_BLOCK_PROFILE_H_
