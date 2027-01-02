/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/apu/xaudio2/xaudio2_audio_system.h"

#include "xenia/apu/apu_flags.h"
#include "xenia/apu/xaudio2/xaudio2_audio_driver.h"

DEFINE_bool(waw_output_stereo, false,
            "WaW only. Mix the six game planes to a stereo source before "
            "XAudio2. Requires waw_audio_queue. Restart to change.", "APU");

namespace xe {
namespace apu {
namespace xaudio2 {

std::unique_ptr<AudioSystem> XAudio2AudioSystem::Create(
    cpu::Processor* processor) {
  return std::make_unique<XAudio2AudioSystem>(processor);
}

XAudio2AudioSystem::XAudio2AudioSystem(cpu::Processor* processor)
    : AudioSystem(processor) {}

XAudio2AudioSystem::~XAudio2AudioSystem() {}

void XAudio2AudioSystem::Initialize() { AudioSystem::Initialize(); }

X_STATUS XAudio2AudioSystem::CreateDriver(size_t index,
                                          xe::threading::Semaphore* semaphore,
                                          AudioDriver** out_driver) {
  assert_not_null(out_driver);
  auto driver = std::make_unique<XAudio2AudioDriver>(semaphore);
  if (check_mix_.load(std::memory_order_relaxed)) {
    driver->EnableChecks();
  }
  if (render_target_.load(std::memory_order_relaxed) &&
      cvars::waw_output_stereo) {
    driver->EnableStereo();
  }
  if (!driver->Initialize()) {
    driver->Shutdown();
    return X_STATUS_UNSUCCESSFUL;
  }

  *out_driver = driver.release();
  return X_STATUS_SUCCESS;
}

AudioDriver* XAudio2AudioSystem::CreateDriver(
    xe::threading::Semaphore* semaphore, uint32_t frequency, uint32_t channels,
    bool need_format_conversion) {
  return new XAudio2AudioDriver(semaphore, frequency, channels,
                                need_format_conversion);
}

void XAudio2AudioSystem::DestroyDriver(AudioDriver* driver) {
  assert_not_null(driver);
  auto xdriver = static_cast<XAudio2AudioDriver*>(driver);
  xdriver->Shutdown();
  assert_not_null(xdriver);
  delete xdriver;
}

}  // namespace xaudio2
}  // namespace apu
}  // namespace xe
