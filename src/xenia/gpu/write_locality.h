/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_WRITE_LOCALITY_H_
#define XENIA_GPU_WRITE_LOCALITY_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace xe::gpu {

// Stage two of the write window. Called with the physical memory lock held.
// Keep watches on live neighbours that the first-stage expansion would drop.
// Every actual write still traps. Never assume adjacent bytes are unchanged,
// never clear a watch here and never widen the first stage's allowed range.
class WriteLocality {
 public:
  struct Stats {
    uint32_t frames = 0, trials = 0, trims = 0, pages = 0, retries = 0;
    uint32_t prefix = 0, active = 0, backoff = 0;
  };

  void Begin(bool enabled) {
    if (enabled_ != enabled) {
      enabled_ = enabled;
      blocks_.fill({});
      spare_ = 0;
      penalty_ = failures_ = 0;
    }
    if (!enabled) return;
    ++frame_;
    ++stats_.frames;
    // At most two unproven blocks per frame. Never retry a producer with a
    // recent second write. Healthy blocks don't consume the probe budget.
    spare_ = penalty_ ? 0u : 2u;
    if (penalty_) --penalty_;
    retries_ = 0;
  }

  void Limit(uint32_t at, uint64_t valid, uint32_t& first, uint32_t& last) {
    if (!enabled_ || first > at || last < at || (first >> 6) != (last >> 6) ||
        (at >> 6) >= blocks_.size()) return;
    Block& b = blocks_[at >> 6];
    const auto age = frame_ - b.last;
    const uint32_t bit = at & 63u;
    if (b.held && age <= 1 && (b.held & (uint64_t(1) << bit))) {
      // We kept a page that is now being written. Restore the original
      // policy for this fault. Cap both per-block and per-frame retries.
      ++stats_.retries;
      b.held = 0;
      b.delay = uint16_t(std::min(1024u, std::max(48u, 2u * b.delay)));
      b.failed = frame_;
      b.hits = 0;
      spare_ = 0;
      if (++retries_ >= 2) penalty_ = 32;
      if (++failures_ >= 4) {
        penalty_ = 128;
        failures_ = 0;
      }
    }
    if (b.seen && !age) return;
    const unsigned start = bit >> 2;
    const bool recent = b.seen && age <= 16;
    const bool same = recent && b.quad == start;
    b.streak = same ? uint8_t(std::min(8, int(b.streak) + 1)) : 1;
    const bool stable = b.streak >= 4;
    if (recent && b.held) {
      if (failures_) --failures_;
      if (b.hits < 8) ++b.hits;
    }
    if (!recent) {
      b.hits = b.steps = 0;
      b.floor = b.low = uint8_t(start);
    } else {
      if (++b.steps == 16) {
        b.floor = b.low;
        b.low = uint8_t(start);
        b.steps = 0;
      }
      b.low = std::min(b.low, uint8_t(start));
    }
    b.held = 0;
    b.seen = true;
    b.quad = uint8_t(start);
    b.last = frame_;
    if (retries_ >= 2 || frame_ - b.failed < b.delay) {
      ++stats_.backoff;
      return;
    }
    // On a moving stream keep only the prefix. On a repeated starting
    // quarter protect both sides, and stop trying if it sweeps the block.
    const uint32_t prefix =
        (at & ~63u) + 4u * uint32_t(std::min(b.floor, b.low));
    const uint32_t lo = std::max(first, stable ? at & ~3u : prefix);
    const uint32_t hi = stable ? std::min(last, at | 3u) : last;
    if (first == lo && last == hi) return;
    const uint64_t saved = valid & (Mask(first, last) & ~Mask(lo, hi));
    const uint32_t count = uint32_t(std::popcount(saved));
    if (count < (stable ? 3u : 12u)) return;
    // Only learn from a trim that has survived to a later visit. A prefix
    // trial cannot establish that the tail was safe.
    if (b.hits < 2 || (stable && !b.full)) {
      if (!spare_) return;
      --spare_;
      ++stats_.trials;
      if (!stable) ++stats_.prefix;
    } else {
      ++stats_.active;
    }
    b.full = stable;
    b.held = saved;
    first = lo;
    last = hi;
    stats_.pages += count;
    ++stats_.trims;
  }

  Stats Consume() {
    Stats result = stats_;
    stats_ = {};
    return result;
  }

 private:
  static uint64_t Mask(uint32_t first, uint32_t last) {
    return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  }
  struct Block {
    uint64_t held = 0;
    uint32_t last = 0, failed = 0;
    uint16_t delay = 0;
    uint8_t hits = 0, quad = 0, streak = 0;
    uint8_t low = 0, floor = 0, steps = 0;
    bool seen = false, full = false;
  };
  std::array<Block, 2048> blocks_{};
  uint32_t frame_ = 0, spare_ = 0, penalty_ = 0, retries_ = 0;
  uint32_t failures_ = 0;
  Stats stats_;
  bool enabled_ = false;
};
}  // namespace xe::gpu
#endif  // XENIA_GPU_WRITE_LOCALITY_H_
