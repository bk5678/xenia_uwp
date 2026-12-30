/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_UPLOAD_TIMING_H_
#define XENIA_GPU_UPLOAD_TIMING_H_

#include <chrono>
#include <cstdint>

namespace xe::gpu {

// One producer, the command processor. Time only a sample of locked scans,
// never cache hits. Count the parts separately so that setup, watch protection
// and copying are not mistaken for GPU execution time. No guest data recorded.
template <typename Clock = std::chrono::steady_clock>
class UploadTiming {
 public:
  enum Stage { kLock, kFind, kSetup, kWatch, kCopy, kRecord, kStages };
  struct Stats {
    uint64_t geometry = 0, geometry_pages = 0;
    uint64_t sampled = 0, sampled_pages = 0, sampled_geometry = 0;
    uint64_t ns[kStages] = {};
  };

  void Enable(bool enabled) {
    enabled_ = enabled;
    active_ = false;
  }

  Stats Consume() {
    Stats result = totals_;
    totals_ = {};
    active_ = false;
    return result;
  }

  void Start() {
    if (!enabled_) return;
    // Vary the stride to avoid repeatedly timing the same periodic upload.
    serial_ = serial_ * 1664525u + 1013904223u;
    active_ = (serial_ >> 27) == 0;
    if (!active_) return;
    sample_ = {};
    previous_ = Clock::now();
  }
  void Mark(Stage stage) {
    if (!active_) return;
    const auto now = Clock::now();
    sample_.ns[stage] += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - previous_)
            .count());
    previous_ = now;
  }
  void Cancel() { active_ = false; }
  void Finish(bool success, bool geometry, uint32_t pages) {
    if (!enabled_ || !success) {
      Cancel();
      return;
    }
    if (geometry) {
      ++totals_.geometry;
      totals_.geometry_pages += pages;
    }
    if (!active_) return;
    Mark(kRecord);
    ++totals_.sampled;
    totals_.sampled_pages += pages;
    totals_.sampled_geometry += uint32_t(geometry);
    for (unsigned i = 0; i < kStages; ++i) totals_.ns[i] += sample_.ns[i];
    Cancel();
  }

 private:
  uint32_t serial_ = 754729u;
  bool enabled_ = false, active_ = false;
  typename Clock::time_point previous_{};
  Stats totals_{}, sample_{};
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_UPLOAD_TIMING_H_
