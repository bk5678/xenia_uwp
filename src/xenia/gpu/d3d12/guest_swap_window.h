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
  GuestWaitCounter submission_wait;
  GuestWaitCounter query_pool_wait;
  GuestWaitCounter query_resolve_wait;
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
    submission_wait = {};
    query_pool_wait = {};
    query_resolve_wait = {};
  }
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_GUEST_SWAP_WINDOW_H_
