/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_UPLOAD_WATCH_BATCH_H_
#define XENIA_GPU_UPLOAD_WATCH_BATCH_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace xe::gpu {

// Re-arm write notifications together for adjacent 4 KiB pages that were
// uploaded separately before one CPU invalidation. The caller holds the
// global critical region. This policy has no authority to mark pages valid,
// skip an upload, change guest permissions or bypass a normal watch check.
class UploadWatchBatch {
 public:
  struct Span {
    uint32_t first;
    uint32_t last;
    bool operator==(const Span&) const = default;
  };

  struct Counts {
    uint32_t groups = 0;
    uint32_t extra_pages = 0;
    uint32_t covered = 0;
    uint32_t conflicts = 0;
    uint32_t active_frames = 0;
  };

  Counts Consume() {
    Counts result = counts_;
    counts_ = {};
    return result;
  }

  void Reset() {
    blocks_.fill({});
    allowance_ = 8;
    remaining_ = hits_ = 0;
    cooldown_ = delay_ = 0;
  }

  void Begin(bool enabled) {
    if (enabled_ != enabled) {
      Reset();
      enabled_ = enabled;
    }
    if (!enabled_) return;
    ++frame_;
    if (hits_ >= 8) delay_ = 0;
    if (cooldown_) {
      --cooldown_;
      remaining_ = 0;
    } else {
      // Grow only after later uploads actually used the extra watches.
      if (!remaining_ && hits_ >= allowance_) {
        allowance_ = std::min(96u, allowance_ + 8u);
      }
      remaining_ = allowance_;
      ++counts_.active_frames;
    }
    hits_ = 0;
  }

  // valid_cpu contains the valid non-GPU pages just before this revocation.
  // Exact revocations include GPU writes, mapping and protection changes.
  void Invalidate(uint32_t first, uint32_t last, uint64_t valid_cpu,
                  bool exact) {
    if (!enabled_ || first > last || last >= kPages) return;
    if (exact || (first >> 6) != (last >> 6)) {
      for (uint32_t i = first >> 6; i <= (last >> 6); ++i) blocks_[i] = {};
      return;
    }
    auto& b = blocks_[first >> 6];
    const uint64_t mask = Mask(first, last);
    // A write into a still-unused watch can add a fault. Cool down this
    // producer and limit trials globally under interleaved reads/writes.
    if (b.pending & mask) {
      ++counts_.conflicts;
      b.delay = std::min(256u, std::max(16u, b.delay * 2u));
      b.conflict = frame_;
      b.ready = 0;
      allowance_ = std::max(2u, allowance_ / 2u);
      if (hits_ < 4 && !cooldown_) {
        delay_ = std::min(128u, std::max(4u, 2u * delay_));
        cooldown_ = delay_;
      }
      remaining_ = 0;
    }
    b.pending &= ~mask;
    b.revoked = frame_;
    // Edges connect pages delivered by two distinct uploads. Only learn
    // from real data, never from a previous watch expansion.
    const uint64_t eligible = valid_cpu & mask & b.delivered;
    const uint64_t joins = b.edges & eligible & (eligible >> 1);
    uint64_t candidates = 0;
    for (uint32_t lane = (first & 63) >> 4; lane <= ((last & 63) >> 4); ++lane) {
      const uint64_t sector = uint64_t(0xFFFF) << (lane * 16);
      if (joins & sector) candidates |= eligible & sector;
    }
    b.ready = candidates;
    b.delivered &= ~mask;
    b.edges &= ~(mask | (mask >> 1));
  }

  // Called once for every physical upload under the same lock as validity
  // publication. The returned interval includes every original page.
  Span Arm(Span request) {
    const auto [first, last] = request;
    if (!enabled_ || first > last || last >= kPages) return request;
    if ((first >> 6) != (last >> 6)) {
      // Do not learn adjacent runs across large uploads.
      for (uint32_t i = first >> 6; i <= (last >> 6); ++i) blocks_[i] = {};
      return request;
    }
    auto& b = blocks_[first >> 6];
    const uint64_t wanted = Mask(first, last);
    if ((b.pending & wanted) == wanted) {
      ++counts_.covered;
      ++hits_;
    }
    b.pending &= ~wanted;
    // An overlapping upload supersedes interior edges. Only count an
    // actual boundary between requests inside the same 64 KiB sector.
    const uint64_t prior = b.delivered & ~wanted;
    b.edges &= ~(wanted & (wanted >> 1));
    b.edges |= ((prior & (wanted >> 1)) | (wanted & (prior >> 1))) &
               UINT64_C(0x7FFF7FFF7FFF7FFF);
    b.delivered |= wanted;
    const uint64_t ready = b.ready;
    b.ready &= ~wanted;
    if (!remaining_ || (first >> 4) != (last >> 4) ||
        frame_ - b.revoked > 2 || frame_ - b.conflict < b.delay ||
        (ready & wanted) != wanted) {
      return request;
    }

    const uint64_t run = ready & (uint64_t(0xFFFF) << (first & 48));
    const uint32_t lo = first + 1 -
        uint32_t(std::countl_one(run << (63 - (first & 63))));
    const uint32_t hi = last +
        uint32_t(std::countr_one(run >> (last & 63))) - 1;
    if (first == lo && last == hi) return request;
    const uint64_t expanded = Mask(lo, hi);
    b.ready &= ~expanded;
    b.pending |= expanded & ~wanted;
    ++counts_.groups;
    counts_.extra_pages += (first - lo) + (hi - last);
    --remaining_;
    return {lo, hi};
  }

 private:
  static uint64_t Mask(uint32_t first, uint32_t last) {
    return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  }
  static constexpr uint32_t kPages = 512u * 1024u * 1024u / 4096u;
  struct Block {
    uint64_t delivered = 0;
    uint64_t edges = 0;
    uint64_t ready = 0;
    uint64_t pending = 0;
    uint32_t revoked = 0;
    uint32_t conflict = 0;
    uint32_t delay = 0;
  };
  std::array<Block, kPages / 64> blocks_{};
  Counts counts_{};
  bool enabled_ = false;
  uint32_t frame_ = 0, delay_ = 0;
  uint32_t allowance_ = 8, remaining_ = 0, hits_ = 0, cooldown_ = 0;
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_UPLOAD_WATCH_BATCH_H_
