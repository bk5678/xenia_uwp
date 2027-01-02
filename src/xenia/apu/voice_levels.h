/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_APU_VOICE_LEVELS_H_
#define XENIA_APU_VOICE_LEVELS_H_

#include <atomic>
#include <cstdint>

namespace xe::apu {

// The initial sync is per registered client. Audio callbacks may ask for
// voice levels concurrently and an unregistered client may reuse a slot.
class VoiceLevels {
 public:
  void Register(bool synchronize) {
    pending_.store(synchronize, std::memory_order_release);
  }

  uint32_t Consume() {
    if (!pending_.load(std::memory_order_acquire)) return 0;
    return pending_.exchange(false, std::memory_order_acq_rel) ? UINT32_MAX : 0;
  }

 private:
  std::atomic<bool> pending_{false};
};

// Early XAudio uses the guest hardware thread number in KPCR for
// per-processor mixing buffers. Never change the host scheduler mask.
constexpr uint8_t RenderCpu(uint32_t title, bool select, uint8_t original) {
  return title == 0x4156081C && select ? uint8_t(4) : original;
}
}  // namespace xe::apu
#endif  // XENIA_APU_VOICE_LEVELS_H_
