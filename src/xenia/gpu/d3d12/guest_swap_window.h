#ifndef XENIA_GPU_D3D12_GUEST_SWAP_WINDOW_H_
#define XENIA_GPU_D3D12_GUEST_SWAP_WINDOW_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

#include "xenia/base/frame_deadline.h"

namespace xe::gpu::d3d12 {

struct GuestWaitCounter {
  uint64_t calls = 0;
  double milliseconds = 0.0;

  template <typename Clock = std::chrono::steady_clock, typename Wait>
  void Measure(Wait&& wait) {
    const auto start = Clock::now();
    wait();
    milliseconds += std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
    ++calls;
  }
};

// Measure from the swap timestamps already collected by the command thread.
// A rolling window is not restarted at a log boundary. A 35-frame window
// longer than a second missed the sustained target. The separate 30 FPS
// deadline still catches a single stall even if the average is high.
struct GuestFrameBudget {
  static constexpr size_t kTarget = 35;
  struct Work {
    uint64_t draws = 0;
    uint64_t uploads = 0;
    uint64_t pages = 0;
    void Add(const Work& more) {
      draws += more.draws;
      uploads += more.uploads;
      pages += more.pages;
    }
  };
  struct Report {
    Work measured, late, worst;
    uint32_t over_target = 0;
    uint32_t windows = 0;
    uint32_t misses = 0;
    double worst_window_ms = 0;
    double worst_frame_ms = -1;
  } report;

  void StartNext() {
    report = {};
    previous = {};
  }

  void Capture(double now, double before, Work cumulative) {
    if (before >= 0.0) {
      const double ms = now - before;
      Work delta{cumulative.draws - previous.draws,
                 cumulative.uploads - previous.uploads,
                 cumulative.pages - previous.pages};
      report.measured.Add(delta);
      if (ms > 1000.0 / kTarget) ++report.over_target;
      if (ms > 1000.0 / 30.0) report.late.Add(delta);
      if (ms > report.worst_frame_ms) {
        report.worst_frame_ms = ms;
        report.worst = delta;
      }
    }
    previous = cumulative;
    if (valid == kTarget) {
      const double elapsed = now - timestamps[cursor];
      ++report.windows;
      if (elapsed > 1000.0) ++report.misses;
      report.worst_window_ms = std::max(report.worst_window_ms, elapsed);
    } else {
      ++valid;
    }
    timestamps[cursor] = now;
    if (++cursor == kTarget) cursor = 0;
  }

 private:
  std::array<double, kTarget> timestamps{};
  size_t cursor = 0, valid = 0;
  Work previous;
};

struct LateFrameWork {
  GuestFrameBudget::Work late;
};
struct GuestSwapDeadline : FrameDeadline<LateFrameWork> {
  using Work = GuestFrameBudget::Work;

  void StartNext() {
    FrameDeadline<LateFrameWork>::StartNext();
    previous_work = {};
  }

  void Add(Clock::time_point now, Work current) {
    const auto old_count = report.count;
    const bool late = Observe(now);
    if (old_count != report.count) {
      if (current.draws < previous_work.draws ||
          current.uploads < previous_work.uploads ||
          current.pages < previous_work.pages) {
        ++report.invalid;
      } else if (late) {
        report.late.Add({current.draws - previous_work.draws,
                         current.uploads - previous_work.uploads,
                         current.pages - previous_work.pages});
      }
    }
    previous_work = current;
  }

 private:
  Work previous_work{};
};

// The six feature flags are stable within a submission and across all
// draws up to the next swap. Charge their counts at those boundaries, even
// when one of the draws returned early or opened a new submission itself.
struct GuestDrawModes {
  uint64_t previous = 0, batches = 0;
  uint64_t compact = 0, fast = 0, stream = 0;
  uint64_t triangles = 0, resident = 0, priority = 0;
  void Charge(uint64_t now, bool use_compact, bool use_fast, bool use_stream,
              bool use_triangles, bool use_resident, bool use_priority) {
    const uint64_t delta = now - previous;
    if (!delta) return;
    previous = now;
    ++batches;
    if (use_compact) compact += delta;
    if (use_fast) fast += delta;
    if (use_stream) stream += delta;
    if (use_triangles) triangles += delta;
    if (use_resident) resident += delta;
    if (use_priority) priority += delta;
  }
};

// Accessed only by the command processor thread. All inputs are host time.
struct GuestSwapWindow {
  static constexpr size_t kIntervals = 120;
  std::array<double, kIntervals> intervals_ms{};
  size_t count = 0;
  uint64_t draws = 0;
  uint64_t pending_pipeline_draws = 0;
  uint64_t draw_samples = 0;
  uint64_t primary_ends = 0;
  uint64_t primary_submits = 0;
  std::array<double, 6> draw_phase_ms{};
  GuestWaitCounter submission_wait;
  GuestWaitCounter query_pool_wait;
  GuestWaitCounter query_resolve_wait;
  double swap_work_ms = 0;
  double previous_ms = -1.0;

  GuestFrameBudget budget;
  GuestSwapDeadline deadline;
  static_assert(GuestSwapDeadline::kIntervals == kIntervals);
  GuestDrawModes modes;

  bool AddTimedSwap(GuestSwapDeadline::Clock::time_point now, uint64_t uploads,
                    uint64_t pages) {
    deadline.Add(now, {draws, uploads, pages});
    return AddSwap(std::chrono::duration<double, std::milli>(
                       now.time_since_epoch()).count(),
                   uploads, pages);
  }

  bool AddSwap(double now, uint64_t uploads = 0, uint64_t pages = 0) {
    budget.Capture(now, previous_ms, {draws, uploads, pages});
    if (previous_ms >= 0.0) {
      intervals_ms[count++] = now - previous_ms;
    }
    previous_ms = now;
    return count == kIntervals;
  }

  void StartNext() {
    budget.StartNext();
    deadline.StartNext();
    modes = {};
    count = 0;
    draws = 0;
    pending_pipeline_draws = 0;
    draw_samples = 0;
    primary_ends = 0;
    primary_submits = 0;
    swap_work_ms = 0;
    draw_phase_ms = {};
    submission_wait = {};
    query_pool_wait = {};
    query_resolve_wait = {};
  }
};

// Sample selected draws, including early returns. Durations are wall time,
// not CPU time. Disabled samples never read the clock.
template <typename Clock = std::chrono::steady_clock>
class GuestDrawSample {
 public:
  explicit GuestDrawSample(GuestSwapWindow* window) : window_(window) {
    if (window_) {
      ++window_->draw_samples;
      last_ = Clock::now();
    }
  }
  GuestDrawSample(const GuestDrawSample&) = delete;
  GuestDrawSample& operator=(const GuestDrawSample&) = delete;
  ~GuestDrawSample() { Mark(phase_); }
  void Mark(size_t phase) {
    if (!window_) return;
    auto now = Clock::now();
    window_->draw_phase_ms[phase_] +=
        std::chrono::duration<double, std::milli>(now - last_).count();
    last_ = now;
    phase_ = phase;
  }
 private:
  GuestSwapWindow* window_;
  typename Clock::time_point last_{};
  size_t phase_ = 0;
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_GUEST_SWAP_WINDOW_H_
