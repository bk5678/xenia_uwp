/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_BASE_GUEST_COST_H_
#define XENIA_BASE_GUEST_COST_H_

#include <atomic>
#include <chrono>
#include <cstdint>

namespace xe::guest_cost {
// Aggregate time of completed calls between two swaps. Intervals may
// overlap. Never infer wall-clock stall time by adding them together.
// No file names, instruction addresses or guest data in these counters.
enum Source { kTranslate, kRead, kTexture, kCount };
struct Batch {
  uint32_t calls = 0, us = 0;
};
inline std::atomic<uint32_t> generation{0};
inline std::atomic<uint64_t> totals[kCount]{};
inline Batch Take(Source kind) {
  auto value = totals[kind].exchange(0, std::memory_order_relaxed);
  return {uint32_t(value), uint32_t(value >> 32)};
}
inline void Begin(bool enable) {
  uint32_t next = generation.fetch_add(2, std::memory_order_acq_rel) + 2;
  generation.store(next & ~1u, std::memory_order_release);
  for (auto& t : totals) t.store(0, std::memory_order_relaxed);
  if (enable) generation.store(next | 1u, std::memory_order_release);
}
class Scope {
 public:
  explicit Scope(Source kind)
      : kind_(kind), epoch_(generation.load(std::memory_order_acquire)) {
    if (epoch_ & 1) start_ = Clock::now();
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  ~Scope() {
    if (!(epoch_ & 1)) return;
    const auto ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                            start_).count();
    if (epoch_ != generation.load(std::memory_order_acquire) || ns < 0) return;
    const auto micros = (uint64_t(ns) + 500) / 1000;
    totals[kind_].fetch_add((micros << 32) | 1, std::memory_order_relaxed);
  }
 private:
  using Clock = std::chrono::steady_clock;
  Source kind_;
  uint32_t epoch_;
  Clock::time_point start_{};
};
}  // namespace xe::guest_cost
#endif  // XENIA_BASE_GUEST_COST_H_
