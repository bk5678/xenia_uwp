/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_XMA_READY_CONTEXTS_H_
#define XENIA_APU_XMA_READY_CONTEXTS_H_

#include <atomic>
#include <bit>
#include <cstdint>

namespace xe::apu {

// The ten XMA kick registers are already bit maps. Publish after enabling
// the contexts, then wake the normal decoder. Work() still checks ownership,
// acquires the original lock and consumes the enable bit. Only the one
// dedicated decoder worker drains this set and signals completion.
class XmaReadyContexts {
 public:
  static constexpr uint32_t kWords = 10;

  void Configure(uint32_t title, bool supported, bool direct) {
    const bool active = title == 0x4156081C && supported && !direct;
    active_.store(active, std::memory_order_release);
    // On entry request one complete sweep for any outstanding old work.
    // Configured before the guest's first thread resumes.
    if (active) {
      for (auto& word : words_) {
        word.store(UINT32_MAX, std::memory_order_release);
      }
    }
  }

  bool active() const { return active_.load(std::memory_order_acquire); }

  void Publish(uint32_t index, uint32_t mask) {
    if (mask && active()) {
      words_[index].fetch_or(mask, std::memory_order_release);
    }
  }

  template <typename Visit>
  bool Drain(Visit visit) {
    bool worked = false;
    for (uint32_t word = 0; word < kWords; ++word) {
      if (!words_[word].load(std::memory_order_acquire)) continue;
      // Clear before visiting. A re-kick of this word while decoding
      // survives for the next pass, even if the previous bit was set.
      auto bits = words_[word].exchange(0, std::memory_order_acq_rel);
      while (bits) {
        const uint32_t id = word * 32 + std::countr_zero(bits);
        worked |= visit(id);
        bits &= bits - 1;
      }
    }
    return worked;
  }

 private:
  std::atomic<bool> active_{false};
  std::atomic<uint32_t> words_[kWords]{};
};

}  // namespace xe::apu

#endif  // XENIA_APU_XMA_READY_CONTEXTS_H_
