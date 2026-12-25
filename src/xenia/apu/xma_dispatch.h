#ifndef XENIA_APU_XMA_DISPATCH_H_
#define XENIA_APU_XMA_DISPATCH_H_

#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstdint>
#include <mutex>

#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace xe::apu {

// A normal kick already waits synchronously for the decoder's completion
// event. Run the same work on the caller without publishing an enabled
// context, so the worker can never race it or leave a stale completion.
class XmaDirectDispatch {
 public:
  void Configure(uint32_t title, bool requested, bool supported) {
    std::lock_guard lock(mutex_);
    enabled_.store(requested && supported && title == 0x4156081C,
                   std::memory_order_release);
  }

  void SetPaused(bool paused) {
    {
      std::lock_guard lock(mutex_);
      paused_ = paused;
    }
    if (!paused) {
      resumed_.notify_all();
    }
  }

  template <typename Decode>
  bool TryKick(uint32_t base, uint32_t mask, Decode decode,
               uint32_t* kick_register = nullptr) {
    if (!enabled_.load(std::memory_order_acquire)) {
      return false;
    }
    std::unique_lock lock(mutex_);
    if (paused_) {
      resumed_.wait(lock, [this] { return !paused_; });
    }
    if (!enabled_.load(std::memory_order_relaxed)) {
      return false;
    }
    if (kick_register) {
      *kick_register = mask;
    }
    // XMA conversion expects round-to-nearest, like a new worker thread.
    // A caller may have a guest rounding mode and exception flags set.
    [[maybe_unused]] ScopedFloatMode saved;
    while (mask) {
      decode(base + std::countr_zero(mask));
      mask &= mask - 1;
    }
    return true;
  }

 private:
  struct ScopedFloatMode {
#if defined(_M_X64) || defined(__x86_64__)
    ScopedFloatMode() : previous(_mm_getcsr()) { _mm_setcsr(0x1F80); }
    ~ScopedFloatMode() { _mm_setcsr(previous); }
    unsigned previous;
#endif
  };
  std::atomic<bool> enabled_{false};
  std::mutex mutex_;
  std::condition_variable resumed_;
  bool paused_ = false;
};

}  // namespace xe::apu

#endif  // XENIA_APU_XMA_DISPATCH_H_
