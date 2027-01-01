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

// Combine coarse activity across controllers for this swap only. No keys,
// directions, user IDs or raw readings are retained. A negative observation
// is not evidence of an idle game. Only latch successful physical reads.
inline constexpr uint32_t kActive = 1, kLeft = 2, kStrongRight = 4, kRT = 8;
inline std::atomic<uint32_t> observed{0};

inline void Mark(uint32_t signal = kActive) {
  if (signal && (observed.load(std::memory_order_relaxed) & signal) != signal) {
    observed.fetch_or(signal, std::memory_order_relaxed);
  }
}

inline uint32_t Take() {
  return observed.exchange(0, std::memory_order_relaxed);
}

template <typename Pad>
uint32_t Classify(const Pad& pad) {
  auto outside = [](int16_t value) { return value < -8000 || value > 8000; };
  auto strong = [](int16_t value) { return value <= -20000 || value >= 20000; };
  const bool left = outside(pad.thumb_lx) || outside(pad.thumb_ly);
  const bool rt = pad.right_trigger > 35;
  if (!left && !rt && pad.left_trigger <= 35 && !outside(pad.thumb_rx) &&
      !outside(pad.thumb_ry)) {
    return 0;
  }
  return kActive | (left ? kLeft : 0) | (rt ? kRT : 0) |
         (strong(pad.thumb_rx) || strong(pad.thumb_ry) ? kStrongRight : 0);
}

template <typename Pad>
bool Active(const Pad& pad) {
  return Classify(pad) != 0;
}

// Align work to the existing deadline's *same* swap intervals. An interval
// spanning a log boundary is attributed to the following report. Preserve
// all unclassified frames so that a stall never disappears from the record.
template <size_t N>
class Work {
 public:
  void Record(size_t count, uint64_t total, uint32_t signal) {
    if (count && count <= N) {
      active_[count - 1] = uint8_t(signal & 15u);
      draws_[count - 1] = total >= previous_ ? total - previous_ : UINT64_MAX;
    }
    previous_ = total;
  }
  std::string Activity() const {
    std::string bits;
    bits.reserve(N);
    for (uint8_t b : active_) bits.push_back(b ? '1' : '0');
    return bits;
  }
  std::string Actions() const {
    std::string bits;
    bits.reserve(N);
    for (uint8_t b : active_) bits.push_back("0123456789abcdef"[b]);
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
  std::array<uint8_t, N> active_{};
};

}  // namespace xe::frame_activity
#endif  // XENIA_BASE_FRAME_ACTIVITY_H_
