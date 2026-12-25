#ifndef XENIA_GPU_D3D12_GUEST_SWAP_WINDOW_H_
#define XENIA_GPU_D3D12_GUEST_SWAP_WINDOW_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>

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

  bool AddSwap(double now) {
    if (previous_ms >= 0.0) {
      intervals_ms[count++] = now - previous_ms;
    }
    previous_ms = now;
    return count == kIntervals;
  }

  void StartNext() {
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
