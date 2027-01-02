/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_UPLOAD_SURVEY_H_
#define XENIA_GPU_UPLOAD_SURVEY_H_

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace xe::gpu {

// Diagnostic only, never used for a residency decision. Sample a rotating
// subset of 4 KiB pages at a prime stride so aligned uploads don't bias
// the sample. Test exact equality only under the existing upload lock.
// Nothing from the sampled pages is logged or written to disk.
class UploadSurvey {
 public:
  static constexpr uint32_t kPages = 1u << 17, kStride = 251;
  static constexpr uint32_t kEntries = (kPages + kStride - 1) / kStride;
  struct Stats {
    uint32_t frames = 0, calls = 0, parts = 0, pages = 0;
    uint32_t observed = 0, again = 0, equal = 0, recent = 0, recent_equal = 0;
    uint32_t few_edits = 0, other = 0;
    uint64_t prepare = 0, protect = 0, transfer = 0, finish = 0, peak = 0;
  };

  void Begin(uint64_t session, bool enabled) {
    if (!enabled || session != session_) {
      samples_.reset();
      session_ = session;
      tried_ = false;
      stats_ = {};
      frame_ = 0;
    }
    if (!enabled) return;
    if (!tried_) {
      samples_.reset(new (std::nothrow) Entry[kEntries]);
      tried_ = true;
    }
    if (!samples_) return;
    ++frame_;
    ++stats_.frames;
    // No clearing needed. A tag match is required across changes in phase.
    phase_ = ((frame_ / 240) * 67 + 59) % kStride;
  }

  bool Time() {
    return samples_ && (++sequence_ % 61) == 1;
  }
  static uint64_t Now() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
  }
  void Observe(uint32_t page, uint32_t size, const uint8_t* bytes) {
    if (!samples_ || !size || page >= kPages || size > kPages - page ||
        !bytes) return;
    const uint32_t rem = page % kStride;
    const uint32_t delta = rem <= phase_ ? phase_ - rem : phase_ + kStride - rem;
    for (uint32_t i = delta; i < size; i += kStride) {
      const uint32_t current = page + i;
      auto& e = samples_[current / kStride];
      const auto* source = bytes + (i << 12);
      ++stats_.observed;
      if (e.valid && e.page == current) {
        const bool same = std::memcmp(e.previous, source, 4096) == 0;
        ++stats_.again;
        stats_.equal += same;
        if (frame_ - e.frame <= 4) {
          ++stats_.recent;
          stats_.recent_equal += same;
        }
        if (!same) {
          // Distinguish small edits from a whole page overwrite.
          unsigned changed = 0;
          for (unsigned offset = 0; offset < 4096 && changed <= 4; offset += 256)
            changed += std::memcmp(e.previous + offset, source + offset, 256) != 0;
          if (changed <= 4) ++stats_.few_edits;
          else ++stats_.other;
        }
      }
      std::memcpy(e.previous, source, 4096);
      e.frame = frame_;
      e.page = current;
      e.valid = true;
    }
  }
  void Part(uint32_t pages, bool first, uint64_t start, uint64_t ready,
            uint64_t armed, uint64_t copied, uint64_t finish) {
    if (!samples_ || ready < start || armed < ready || copied < armed ||
        finish < copied) return;
    stats_.calls += first;
    ++stats_.parts;
    stats_.pages += pages;
    stats_.prepare += ready - start;
    stats_.protect += armed - ready;
    stats_.transfer += copied - armed;
    stats_.finish += finish - copied;
    if (finish - start > stats_.peak) stats_.peak = finish - start;
  }
  Stats Take() { return std::exchange(stats_, Stats{}); }

 private:
  struct Entry {
    uint8_t previous[4096];
    bool valid = false;
    uint32_t page = 0, frame = 0;
  };
  static_assert(sizeof(Entry) * kEntries < 2200000);
  Stats stats_{};
  bool tried_ = false;
  uint64_t session_ = 0;
  uint32_t phase_ = 0, frame_ = 0, sequence_ = 0;
  std::unique_ptr<Entry[]> samples_;
};

}  // namespace xe::gpu
#endif  // XENIA_GPU_UPLOAD_SURVEY_H_
