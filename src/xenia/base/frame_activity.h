/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_BASE_FRAME_ACTIVITY_H_
#define XENIA_BASE_FRAME_ACTIVITY_H_

#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>

namespace xe::frame_activity {

// One yes/no activity latch. No key values, directions, user IDs or samples
// are retained. Set only on successful real gamepad reads before smoke input.
// Lack of a positive observation is not evidence of an idle game.
inline std::atomic<bool> moved{false};

inline void Mark() {
  if (!moved.load(std::memory_order_relaxed)) {
    moved.store(true, std::memory_order_relaxed);
  }
}

inline bool Take() {
  return moved.exchange(false, std::memory_order_relaxed);
}

template <typename Pad>
bool Active(const Pad& pad) {
  auto outside = [](int16_t value) { return value < -8000 || value > 8000; };
  return outside(pad.thumb_lx) || outside(pad.thumb_ly) ||
         outside(pad.thumb_rx) || outside(pad.thumb_ry) ||
         pad.left_trigger > 35 || pad.right_trigger > 35;
}

// Align work to the existing deadline's *same* swap intervals. An interval
// spanning a log boundary is attributed to the following report. Preserve
// all unclassified frames so that a stall never disappears from the record.
template <size_t N>
class Work {
 public:
  void Record(size_t count, uint64_t total, bool positive) {
    if (count && count <= N) {
      active_[count - 1] = positive;
      draws_[count - 1] = total >= previous_ ? total - previous_ : UINT64_MAX;
    }
    previous_ = total;
  }
  std::string Activity() const {
    std::string bits;
    bits.reserve(N);
    for (bool b : active_) bits.push_back(b ? '1' : '0');
    return bits;
  }
  std::string Draws() const {
    std::string text;
    text.reserve(6 * N);
    for (uint64_t draws : draws_) {
      char digits[24];
      auto end = std::to_chars(digits, digits + sizeof(digits), draws);
      if (!text.empty()) text.push_back(',');
      text.append(digits, size_t(end.ptr - digits));
    }
    return text;
  }
  void Reset() { *this = {}; }

 private:
  uint64_t previous_ = 0;
  std::array<uint64_t, N> draws_{};
  std::array<bool, N> active_{};
};

}  // namespace xe::frame_activity
#endif  // XENIA_BASE_FRAME_ACTIVITY_H_
