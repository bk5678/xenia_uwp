/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_STREAM_UPLOAD_WINDOW_H_
#define XENIA_GPU_STREAM_UPLOAD_WINDOW_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace xe::gpu {

// The caller holds the global critical region for every operation, including
// frame changes and statistics. Only narrow *optional* write-watch expansion.
// The original requested page and all GPU-written boundaries are preserved.
class StreamUploadWindow {
 public:
  struct Counts {
    uint32_t frames = 0;
    uint32_t faults = 0;
    uint32_t narrow = 0;
    uint32_t kept = 0;
    uint32_t sweeps = 0;
  };

  void BeginFrame(bool enabled) {
    if (enabled != enabled_) {
      history_.fill({});
      enabled_ = enabled;
    }
    ++frame_;
    if (enabled) ++counts_.frames;
  }

  Counts Consume() {
    Counts result = counts_;
    counts_ = {};
    return result;
  }

  void Limit(uint32_t requested, uint64_t valid, uint32_t& first,
             uint32_t& last) {
    if (!enabled_ || first > requested || last < requested ||
        (first >> 6) != (last >> 6) || (last >> 6) >= history_.size()) {
      return;
    }
    ++counts_.faults;
    Block& b = history_[requested >> 6];
    const uint32_t lane = (requested >> 4) & 3u;
    const uint32_t age = frame_ - b.last;
    const bool recent = b.seen && age <= 4;
    const bool same = b.lane == lane;
    // A second quarter touched in the same frame is likely a streaming
    // writer. Respond immediately and back off exponentially for repeated
    // sweeps. A successful split lets us shorten the next cooldown.
    if (recent && !same && age <= 1 && b.split) {
      ++counts_.sweeps;
      b.delay = uint8_t(std::min(128u, std::max(4u, 2u * b.delay)));
      b.cooling = true;
      b.conflict = frame_;
    } else if (b.split && same && age) {
      b.delay = uint8_t(b.delay / 2);
    }
    b.seen = true;
    b.lane = uint8_t(lane);
    b.last = frame_;
    b.split = false;
    if (b.cooling) {
      if (frame_ - b.conflict < b.delay) return;
      b.cooling = false;
    }
    if (!recent || !same) return;

    const uint64_t wide = (UINT64_MAX << (first & 63)) &
                          (UINT64_MAX >> (63 - (last & 63)));
    const uint64_t extra = valid & wide & ~(uint64_t(0xFFFF) << (lane * 16));
    // Do not split when there is little to reuse, or only one live page.
    if (!(extra & (extra - 1))) return;
    first = std::max(first, requested & ~uint32_t(15));
    last = std::min(last, requested | uint32_t(15));
    b.split = true;
    ++counts_.narrow;
    counts_.kept += uint32_t(std::popcount(extra));
  }

 private:
  struct Block {
    uint32_t last = 0;
    uint32_t conflict = 0;
    uint8_t lane = 0;
    uint8_t delay = 0;
    bool seen = false;
    bool cooling = false;
    bool split = false;
  };

  // 512 MB / (4 KB * 64 pages). No allocation in callbacks.
  std::array<Block, 2048> history_{};
  Counts counts_;
  uint32_t frame_ = 0;
  bool enabled_ = false;
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_STREAM_UPLOAD_WINDOW_H_
