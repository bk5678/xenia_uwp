/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_BASE_FRAME_DEADLINE_H_
#define XENIA_BASE_FRAME_DEADLINE_H_

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace xe {

// The operating limit applies to each frame. Keep the native time
// points until after subtraction. No floating-point rounding, smoothing,
// discarded slow frames, or reset of the preceding swap at a report boundary.
template <typename Extra>
struct FrameDeadline {
  using Clock = std::chrono::steady_clock;
  static constexpr size_t kIntervals = 120;
  static constexpr std::chrono::milliseconds kLimit{15};
  static_assert(Clock::is_steady);
  struct Report : Extra {
    std::array<uint64_t, kIntervals> ns{};
    uint64_t peak_ns = 0;
    uint64_t longest = 0;
    uint32_t count = 0;
    uint32_t missed = 0;
    uint32_t invalid = 0;

    // One compact record per window. Consumers can independently recount
    // every interval, including a miss only one clock tick over the limit.
    std::string Intervals() const {
      std::string text;
      text.reserve(count * 10);
      for (size_t i = 0; i < count; ++i) {
        char digits[24];
        const auto end = std::to_chars(digits, digits + sizeof(digits), ns[i]);
        if (i) text.push_back(',');
        text.append(digits, size_t(end.ptr - digits));
      }
      return text;
    }
  } report;

  void StartNext() { report = {}; }

  // One event from the same sequential producer. A report reset preserves
  // the preceding timestamp and the length of a continuing late streak.
  bool Observe(Clock::time_point now) {
    first_failure = false;
    bool late = false;
    if (started && report.count < kIntervals) {
      const auto elapsed = now - previous;
      const std::chrono::nanoseconds ns = elapsed;
      const uint64_t sample = ns.count() > 0 ? uint64_t(ns.count()) : 0;
      report.ns[report.count++] = sample;
      ++interval;
      report.peak_ns = std::max(report.peak_ns, sample);
      if (!sample) ++report.invalid;
      late = elapsed > kLimit;
      if (late) {
        first_failure = ++report.missed == 1;
        report.longest = std::max(report.longest, ++streak);
      } else {
        streak = 0;
      }
    }
    started = true;
    previous = now;
    return late;
  }

  uint64_t interval = 0;
  bool first_failure = false;

 private:
  bool started = false;
  Clock::time_point previous{};
  uint64_t streak = 0;
};

// Copied alongside a rendered image through the existing mailbox.
// Zero disables timing. No title or image content is included in the log.
struct OutputFrameTag {
  uint64_t session = 0;
  uint64_t sequence = 0;
};

struct PresentCounts {
  uint64_t skipped = 0;
};

struct PresentDeadline : FrameDeadline<PresentCounts> {
  // Call only for successful presents with a guest image. Repainting the
  // same image cannot increase the measured guest presentation rate.
  bool Add(OutputFrameTag tag, Clock::time_point now) {
    if (!tag.session || !tag.sequence) return false;
    if (tag.session != last.session) *this = {};
    if (tag.sequence <= last.sequence) {
      if (tag.sequence < last.sequence) ++report.invalid;
      return false;
    }
    report.skipped += tag.sequence - last.sequence - 1;
    last = tag;
    Observe(now);
    return true;
  }
  OutputFrameTag last{};
};

}  // namespace xe

#endif  // XENIA_BASE_FRAME_DEADLINE_H_
