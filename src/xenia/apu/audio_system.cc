/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/apu/audio_system.h"

#include <cstring>
#include <limits>
#include <memory>

#include "xenia/apu/audio_flow.h"
#include "xenia/base/mixer_audit.h"
#include "xenia/cpu/ppc/ppc_context.h"

#include "xenia/apu/apu_flags.h"
#include "xenia/apu/audio_driver.h"
#include "xenia/apu/render_queue.h"
#include "xenia/apu/xma_decoder.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/base/ring_buffer.h"
#include "xenia/base/string_buffer.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/kernel/kernel_state.h"

// As with normal Microsoft, there are like twelve different ways to access
// the audio APIs. Early games use XMA*() methods almost exclusively to touch
// decoders. Later games use XAudio*() and direct memory writes to the XMA
// structures (as opposed to the XMA* calls), meaning that we have to support
// both.
//
// For ease of implementation, most audio related processing is handled in
// AudioSystem, and the functions here call off to it.
// The XMA*() functions just manipulate the audio system in the guest context
// and let the normal AudioSystem handling take it, to prevent duplicate
// implementations. They can be found in xboxkrnl_audio_xma.cc

DEFINE_int32(waw_audio_queue, 0,
             "WaW XAudio2 only. Adaptive 6-24 frame queue limit. "
             "Zero preserves the original pacing.",
             "APU");
DEFINE_bool(waw_render_cpu, false,
            "WaW only. Place the XAudio render callback on guest CPU 4. "
            "This changes the guest processor role only.", "APU");
DEFINE_bool(waw_voice_sync, false,
            "WaW only. Ask each new mixer client to initialize voice "
            "category gains once through the standard XAudio imports.",
            "APU");
DEFINE_bool(waw_audio_refill, true,
            "WaW XAudio2 only. Allow one prompt refill at low depth when "
            "waw_audio_queue is enabled.",
            "APU");

namespace xe {
namespace apu {

// Only the audio worker participates in the audio pause fence. Other
// threads may be suspended by the emulator while it holds the global
// critical region, so they must still take that lock before submitting.
static thread_local const void* callback_slot = nullptr;
static thread_local std::unique_ptr<mixer_audit::Record> mix_record;

static void ReportMix(mixer_audit::Record& record) {
  for (unsigned q = 0; q < 2; ++q) {
    const auto& b = record.counts[q];
    XELOGI("WAW_VMX quiet={} samples={} sites={} touched={} visits={} "
           "active={} physical={} source={} source_active={} stereo={} "
           "start={} read_edge={} write_edge={} stores={} store_active={}",
           q, b.samples, mixer_audit::next_site.load(std::memory_order_relaxed),
           b.touched, b.visits, b.active, b.physical, b.source, b.source_active,
           b.stereo, b.near_zero, b.read_edge, b.write_edge, b.stores,
           b.stores_active);
  }

  // Index by translation sequence within this process. Do not log any
  // guest addresses, instructions or sound data. Limit rows per window.
  if (record.counts[0].samples >= 5 && record.counts[1].samples >= 5) {
    unsigned rows = 0;
    for (int pass = 0; pass < 2 && rows < 32; ++pass) {
      for (unsigned i = 0; i < mixer_audit::kSites && rows < 32; ++i) {
        const auto& t = record.totals[i];
        const bool direct = t.direct[0] || t.direct[1];
        if ((pass == 0) != direct || (!t.hits[0] && !t.hits[1])) continue;
        if (!direct && (t.hits[0] + t.hits[1] < 240 ||
                        bool(t.nonempty[0]) == bool(t.nonempty[1]))) continue;
        XELOGI("WAW_VECTOR site={} op={} live={},{},{},{} quiet={},{},{},{}",
               i, t.type, t.frames[0], t.hits[0], t.nonempty[0], t.direct[0],
               t.frames[1], t.hits[1], t.nonempty[1], t.direct[1]);
        ++rows;
      }
    }
  }
  record.ResetWindow();
}

AudioSystem::AudioSystem(cpu::Processor* processor)
    : memory_(processor->memory()),
      processor_(processor),
      worker_running_(false) {
  for (size_t i = 0; i < kMaximumClientCount; ++i) {
    client_semaphores_[i] =
        xe::threading::Semaphore::Create(0, kMaximumQueuedFrames);
  }
  pending_work_event_ = xe::threading::Event::CreateAutoResetEvent(false);
  assert_not_null(pending_work_event_);

  xma_decoder_ = std::make_unique<xe::apu::XmaDecoder>(processor_);

  resume_event_ = xe::threading::Event::CreateAutoResetEvent(false);
  assert_not_null(resume_event_);
}

AudioSystem::~AudioSystem() {
  if (xma_decoder_) {
    xma_decoder_->Shutdown();
  }
}

X_STATUS AudioSystem::Setup(kernel::KernelState* kernel_state) {
  X_STATUS result = xma_decoder_->Setup(kernel_state);
  if (result) {
    return result;
  }

  worker_running_ = true;
  worker_thread_ =
      kernel::object_ref<kernel::XHostThread>(new kernel::XHostThread(
          kernel_state, 128 * 1024, 0,
          [this]() {
            WorkerThreadMain();
            return 0;
          },
          kernel_state->GetSystemProcess()));
  // As we run audio callbacks the debugger must be able to suspend us.
  worker_thread_->set_can_debugger_suspend(true);
  worker_thread_->set_name("Audio Worker");
  const auto created = worker_thread_->Create();
  if (XFAILED(created)) {
    worker_running_ = false;
    worker_thread_.reset();
    return created;
  }
  default_render_cpu_ = worker_thread_->active_cpu();
  // Set high priority for this thread for better pacing.
  worker_thread_->SetPriority(24);
  return X_STATUS_SUCCESS;
}

void AudioSystem::BeginTitle(uint32_t title_id) {
  auto global_lock = global_critical_region_.Acquire();
  check_mix_ = title_id == 0x4156081C;
  if (worker_thread_) {
    const uint8_t cpu = RenderCpu(title_id, cvars::waw_render_cpu,
                                  default_render_cpu_);
    if (worker_thread_->active_cpu() != cpu) {
      worker_thread_->SetActiveCpu(cpu, false);
    }
    if (check_mix_) {
      XELOGI("WAW_RENDER default={} guest={} selected={}", default_render_cpu_,
             worker_thread_->active_cpu(), cvars::waw_render_cpu);
    }
  }
  render_target_ = RenderQueue::Target(title_id, cvars::waw_audio_queue);
  // The worker may briefly raise its own priority on a measured shortage.
}

void AudioSystem::ConfigureRenderQueue(AudioDriver* driver) {
  const uint32_t target = render_target_.load(std::memory_order_relaxed);
  if (!target) return;
  if (auto* queue = driver->render_queue()) {
    // Start only after the registered stream has primed its initial reserve.
    driver->Pause();
    queue->Configure(target);
    XELOGI("WAW_AUDIO queue enabled limit={} prime={}", target,
           queue->prime());
  }
}

void AudioSystem::WorkerThreadMain() {
  // Initialize driver and ringbuffer.
  Initialize();

  // Keep the worker parked when idle. An overloaded client may already
  // be late every time through here, so acknowledge pauses even if no
  // timed wait was needed. Only boost the host worker to refill an actual
  // shortage, never a guest thread or an unrelated title.
  auto* host = xe::threading::Thread::GetCurrentThread();
  bool boosted = false;
  auto priority = [&](bool urgent) {
    if (!host || boosted == urgent) return;
    using Priority = xe::threading::ThreadPriority;
    if (urgent) {
      if (host->priority() != Priority::kNormal) return;
      host->set_priority(Priority::kAboveNormal);
    } else if (host->priority() == Priority::kAboveNormal) {
      host->set_priority(Priority::kNormal);
    }
    boosted = urgent;
  };
  auto clock_us = []() -> uint64_t {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
  };
  auto interval_us = []() -> uint64_t {
    const double scalar = xe::Clock::guest_time_scalar();
    return scalar > 0.0 ? static_cast<uint64_t>(kAudioPumpInterval / scalar)
                        : kAudioPumpInterval;
  };

  while (worker_running_) {
    if (paused_) {
      priority(false);
      pause_fence_.Signal();
      xe::threading::Wait(resume_event_.get(), false);
      continue;
    }
    uint64_t now = clock_us();
    size_t client_index = kMaximumClientCount;
    uint64_t earliest_pump_us = std::numeric_limits<uint64_t>::max();
    uint64_t generation = 0;
    bool reserve_at_submit = false;
    bool urgent = false;
    uint32_t client_callback = 0;
    uint32_t client_callback_arg = 0;
    {
      auto global_lock = global_critical_region_.AcquireDeferred();
      if (!render_target_.load(std::memory_order_relaxed)) global_lock.lock();
      std::lock_guard<std::mutex> render_lock(render_mutex_);
      for (size_t i = 0; i < kMaximumClientCount; ++i) {
        if (!clients_[i].in_use ||
            clients_[i].next_pump_us >= earliest_pump_us) {
          continue;
        }
        earliest_pump_us = clients_[i].next_pump_us;
        client_index = i;
      }

      if (client_index != kMaximumClientCount) {
        generation = clients_[client_index].generation;
        client_callback = clients_[client_index].callback;
        client_callback_arg = clients_[client_index].wrapped_callback_arg;

        auto* driver = clients_[client_index].driver;
        auto* queue = driver ? driver->render_queue() : nullptr;
        reserve_at_submit = queue && queue->active();
        if (reserve_at_submit && queue->urgent() && cvars::waw_audio_refill) {
          now = clock_us();
          auto& due = clients_[client_index].next_pump_us;
          if (queue->TryRefill(now, kAudioIntervalSlack, due)) {
            earliest_pump_us = due;
          }
        }
        if (!reserve_at_submit) {
          clients_[client_index].next_pump_us =
              (earliest_pump_us > now ? earliest_pump_us : now) + interval_us();
        }
      }
    }

    // No clients yet: park until one registers or we're told to stop.
    if (client_index == kMaximumClientCount) {
      priority(false);
      xe::threading::Wait(pending_work_event_.get(), true);
      continue;
    }

    // Pace to kAudioIntervalSlack ahead of the deadline.
    const uint64_t wake_target_us = earliest_pump_us > kAudioIntervalSlack
                                        ? earliest_pump_us - kAudioIntervalSlack
                                        : 0;
    if (wake_target_us > now) {
      const std::chrono::milliseconds timeout((wake_target_us - now) / 1000);
      auto result =
          xe::threading::Wait(pending_work_event_.get(), true, timeout);
      if (result == xe::threading::WaitResult::kSuccess) continue;

      const uint64_t now_precise = clock_us();
      if (wake_target_us > now_precise) {
        xe::threading::NanoSleepPrecise((wake_target_us - now_precise) * 1000);
      }
    }

    // The feedback path reserves a slot only at real submission. Some
    // callbacks wake another guest thread or return without any audio.
    if (!worker_running_ || paused_) continue;
    {
      auto& client = clients_[client_index];
      std::lock_guard<std::mutex> guard(client.lock);
      bool pump = true;
      {
        std::lock_guard<std::mutex> render_lock(render_mutex_);
        // Revalidate the registration after the timed wait, before advancing
        // a deadline or touching a callback argument. A replacement can
        // reuse the same slot or even the same address.
        if (generation != client.generation || !client.in_use ||
            !client.driver) {
          continue;
        }
        if (reserve_at_submit) {
          auto* queue = client.driver->render_queue();
          pump = queue->Schedule(interval_us(), clock_us(), client.next_pump_us);
          urgent = queue->urgent();
        }
      }
      priority(urgent);
      if (!pump || !client_callback) continue;
      if (!reserve_at_submit &&
          xe::threading::Wait(client_semaphores_[client_index].get(), false,
                              std::chrono::milliseconds(0)) !=
              xe::threading::WaitResult::kSuccess) {
        continue;
      }

      SCOPE_profile_cpu_i("apu", "xe::apu::AudioSystem->client_callback");
      uint64_t args[] = {client_callback_arg};
      auto* context = worker_thread_->thread_state()->context();
      if (mixer_audit::enabled.load(std::memory_order_acquire)) {
        if (!mix_record) mix_record = std::make_unique<mixer_audit::Record>();
        mixer_audit::callback = true;
        context->mix_counters = mix_record->Begin();
      }
      callback_slot = reserve_at_submit ? &client : nullptr;
      processor_->Execute(worker_thread_->thread_state(), client_callback, args,
                          xe::countof(args));
      callback_slot = nullptr;
      if (mixer_audit::callback) {
        context->mix_counters = nullptr;
        mixer_audit::callback = false;
        mix_record->End();
      }
    }
  }
  priority(false);
  worker_running_ = false;

  // TODO(benvanik): call module API to kill?
}

int AudioSystem::FindFreeClient() {
  for (int i = 0; i < kMaximumClientCount; i++) {
    auto& client = clients_[i];
    if (!client.in_use) {
      return i;
    }
  }

  return -1;
}

void AudioSystem::Initialize() {}

void AudioSystem::Shutdown() {
  worker_running_ = false;
  resume_event_->Set();
  pending_work_event_->Set();
  if (worker_thread_) {
    worker_thread_->Wait(0, 0, 0, nullptr);
    worker_thread_.reset();
  }

  // Unregister all active clients to shut down their audio drivers before
  // the semaphores are destroyed with this AudioSystem.
  {
    auto global_lock = global_critical_region_.Acquire();
    for (size_t i = 0; i < kMaximumClientCount; ++i) {
      if (clients_[i].in_use) {
        RetireClient(i);
      }
    }
  }
}

X_STATUS AudioSystem::RegisterClient(uint32_t callback, uint32_t callback_arg,
                                     size_t* out_index) {
  auto global_lock = global_critical_region_.Acquire();

  auto index = FindFreeClient();
  assert_true(index >= 0);

  auto client_semaphore = client_semaphores_[index].get();
  auto ret = client_semaphore->Release(kMaximumQueuedFrames, nullptr);
  assert_true(ret);

  AudioDriver* driver;
  auto result = CreateDriver(index, client_semaphore, &driver);
  if (XFAILED(result)) {
    XELOGE("AudioSystem::RegisterClient: CreateDriver failed for index={}",
           index);
    return result;
  }
  assert_not_null(driver);
  XELOGI(
      "AudioSystem::RegisterClient: driver created for index={}, driver={:p}",
      index, (void*)driver);

  uint32_t ptr = memory()->SystemHeapAlloc(0x4);
  xe::store_and_swap<uint32_t>(memory()->TranslateVirtual(ptr), callback_arg);

  ConfigureRenderQueue(driver);
  {
    std::lock_guard<std::mutex> render_lock(render_mutex_);
    clients_[index].next_pump_us = 0;
    clients_[index].driver = driver;
    clients_[index].callback = callback;
    clients_[index].callback_arg = callback_arg;
    clients_[index].wrapped_callback_arg = ptr;
    clients_[index].levels.Register(check_mix_ && cvars::waw_voice_sync);
    clients_[index].in_use = true;
  }

  // Wake the worker so it re-scans and starts pacing this client immediately.
  pending_work_event_->Set();

  XELOGI("AudioSystem::RegisterClient: client {} registered successfully",
         index);

  if (out_index) {
    *out_index = index;
  }

  return X_STATUS_SUCCESS;
}

void AudioSystem::ObserveVoiceBoundary(bool kick) {
  if (mixer_audit::callback) return;
  const bool audit = mixer_audit::enabled.load(std::memory_order_acquire);
  if (!audit && !mixer_audit::direct_lanes.load(std::memory_order_relaxed)) return;
  auto* thread = cpu::ThreadState::Get();
  if (!thread || !thread->context()) return;
  if (!mixer_audit::compiling_voice) {
    mixer_audit::compiling_voice = true;
    if (mixer_audit::VoiceLanes()) XELOGI("WAW_LANES mixer ready");
  }
  if (!audit) return;
  auto& probe = thread->voice_probe;
  if (!probe) {
    probe = std::make_shared<mixer_audit::Voice>();
    auto* mixer = kernel::XThread::GetCurrentThread();
    XELOGI("WAW_VOICE source={} cpu={}", kick ? "xma" : "category",
           mixer ? int(mixer->active_cpu()) : -1);
  }
  if (probe->Finish(kick)) {
    const auto& record = probe->record;
    const auto& direct = record.counts[0];
    const auto& other = record.counts[1];
    XELOGI("WAW_VOICE kicks={} queries={} sites={} direct={} other={} "
           "rings={} active={} physical={} loads={} live={} stores={} kept={}",
           probe->kicks, probe->queries,
           mixer_audit::next_site.load(std::memory_order_relaxed),
           direct.samples, other.samples, direct.source, direct.source_active,
           direct.physical + other.physical, direct.visits + other.visits,
           direct.active + other.active, direct.stores + other.stores,
           direct.stores_active + other.stores_active);
    // Emit a bounded number of complete windows only during diagnostics.
    if (probe->one_piece && probe->split &&
        (probe->windows < 12 || !(probe->windows % 16))) {
      XELOGI("WAW_COMPARE regular={} split={}", probe->one_piece, probe->split);
      for (unsigned j = 0; j < mixer_audit::kSites; ++j) {
        const auto& t = probe->segments[j];
        if (!t.frames[0] && !t.frames[1]) continue;
        XELOGI("WAW_INPUT site={} op={} ring={} in={},{},{},{},{} out={},{},{},{},{}",
               j, t.type, t.direct[0] + t.direct[1], t.frames[0], t.hits[0],
               t.nonempty[0], t.lane[0], t.changes[0], t.frames[1], t.hits[1],
               t.nonempty[1], t.lane[1], t.changes[1]);
      }
    }
    probe->ResetWindow();
  }
  thread->context()->mix_counters = probe->Start();
}

uint32_t AudioSystem::TakeVoiceLevelMask(size_t index) {
  if (mixer_audit::ObserveOrRoute()) {
    ObserveVoiceBoundary(false);
  }
  if (index >= kMaximumClientCount) return 0;
  const auto mask = clients_[index].levels.Consume();
  if (mask) XELOGI("WaW audio client initialization requested");
  return mask;
}

void AudioSystem::SubmitFrame(size_t index, float* samples) {
  SCOPE_profile_cpu_f("apu");

  auto global_lock = global_critical_region_.AcquireDeferred();
  // A synchronous XAudio2 mix owns this registration until the callback
  // returns. Read guest memory before taking the inner lock, so a fault
  // cannot invert lock order. Both supported layouts contain 1536 floats.
  alignas(32) float packet[AudioDriver::kFrameSamplesMax];
  if (index < kMaximumClientCount && callback_slot == &clients_[index] &&
      samples) {
    std::memcpy(packet, samples, sizeof(packet));
    samples = packet;
  } else {
    global_lock.lock();
  }
  std::lock_guard<std::mutex> render_lock(render_mutex_);
  assert_true(index < kMaximumClientCount);
  if (index >= kMaximumClientCount || !clients_[index].in_use ||
      !clients_[index].driver) {
    XELOGW(
        "SubmitFrame called for invalid/unregistered client index {} "
        "(in_use={}, driver={:p})",
        index, index < kMaximumClientCount ? clients_[index].in_use : false,
        index < kMaximumClientCount ? (void*)clients_[index].driver : nullptr);

    // Submit silence instead of dropping the frame to maintain the callback
    // chain.  If we don't submit anything, the audio driver's OnBufferEnd
    // callback will never fire, causing the semaphore to leak.
    if (index < kMaximumClientCount && clients_[index].driver) {
      static float silence[apu::AudioDriver::kFrameSamplesMax] = {0};
      (clients_[index].driver)->SubmitFrame(silence);
    }
    return;
  }
  auto& client = clients_[index];
  if (mixer_audit::callback && mix_record->sampled && samples &&
      mix_record->Observe(AudioFlow::Empty(samples, AudioDriver::kFrameSizeMax))) {
    ReportMix(*mix_record);
  }
  client.driver->SubmitFrame(samples);
  // A guest callback may have delegated the work. In that case the worker
  // can already be waiting on the old deadline. Schedule only one bounded
  // early wake, under the same lock as Schedule and only for fresh audio.
  if (callback_slot != &client && cvars::waw_audio_refill && worker_running_ &&
      !paused_) {
    auto* queue = client.driver->render_queue();
    if (queue && queue->urgent()) {
      const auto now = std::chrono::steady_clock::now().time_since_epoch();
      const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now);
      if (queue->TryRefill(uint64_t(us.count()), kAudioIntervalSlack,
                           client.next_pump_us)) {
        pending_work_event_->Set();
      }
    }
  }
}

// Called under the lifecycle lock, with no callback executing on this slot.
void AudioSystem::RetireClient(size_t index) {
  auto& client = clients_[index];
  AudioDriver* driver;
  uint32_t arg;
  {
    std::lock_guard<std::mutex> render_lock(render_mutex_);
    client.levels.Register(false);
    ++client.generation;
    driver = client.driver;
    arg = client.wrapped_callback_arg;
    client.driver = nullptr;
    client.callback = client.callback_arg = client.wrapped_callback_arg = 0;
    client.in_use = false;
  }
  if (driver) DestroyDriver(driver);
  if (arg) memory()->SystemHeapFree(arg);
}

void AudioSystem::UnregisterClient(size_t index) {
  SCOPE_profile_cpu_f("apu");

  assert_true(index < kMaximumClientCount);
  if (index >= kMaximumClientCount) return;
  // A guest callback may call SubmitFrame while holding the client lock.
  // Match its lock order so teardown never waits for it with the global lock.
  std::lock_guard<std::mutex> guard(clients_[index].lock);
  auto global_lock = global_critical_region_.Acquire();
  RetireClient(index);
  pending_work_event_->Set();

  // Drain the semaphore of its count.
  auto client_semaphore = client_semaphores_[index].get();
  xe::threading::WaitResult wait_result;
  do {
    wait_result = xe::threading::Wait(client_semaphore, false,
                                      std::chrono::milliseconds(0));
  } while (wait_result == xe::threading::WaitResult::kSuccess);
  assert_true(wait_result == xe::threading::WaitResult::kTimeout);
}

bool AudioSystem::Save(ByteStream* stream) {
  std::lock_guard<std::mutex> render_lock(render_mutex_);
  stream->Write(kAudioSaveSignature);

  // Count the number of used clients first.
  // Any gaps should be handled gracefully.
  uint32_t used_clients = 0;
  for (int i = 0; i < kMaximumClientCount; i++) {
    if (clients_[i].in_use) {
      used_clients++;
    }
  }

  stream->Write(used_clients);
  for (uint32_t i = 0; i < kMaximumClientCount; i++) {
    auto& client = clients_[i];
    if (!client.in_use) {
      continue;
    }

    stream->Write(i);
    stream->Write(client.callback);
    stream->Write(client.callback_arg);
    stream->Write(client.wrapped_callback_arg);
  }

  return true;
}

bool AudioSystem::Restore(ByteStream* stream) {
  if (stream->Read<uint32_t>() != kAudioSaveSignature) {
    XELOGE("AudioSystem::Restore - Invalid magic value!");
    return false;
  }

  uint32_t num_clients = stream->Read<uint32_t>();
  for (uint32_t i = 0; i < num_clients; i++) {
    auto id = stream->Read<uint32_t>();
    assert_true(id < kMaximumClientCount);

    auto& client = clients_[id];

    // Reset the semaphore and recreate the driver ourselves.
    if (client.driver) {
      UnregisterClient(id);
    }

    const auto callback = stream->Read<uint32_t>();
    const auto arg = stream->Read<uint32_t>();
    const auto wrapped = stream->Read<uint32_t>();
    auto global_lock = global_critical_region_.Acquire();
    auto client_semaphore = client_semaphores_[id].get();
    auto ret = client_semaphore->Release(kMaximumQueuedFrames, nullptr);
    assert_true(ret);

    AudioDriver* driver = nullptr;
    auto status = CreateDriver(id, client_semaphore, &driver);
    if (XFAILED(status)) {
      XELOGE(
          "AudioSystem::Restore - Call to CreateDriver failed with status "
          "{:08X}",
          status);
      return false;
    }

    assert_not_null(driver);
    ConfigureRenderQueue(driver);
    {
      std::lock_guard<std::mutex> render_lock(render_mutex_);
      client.callback = callback;
      client.callback_arg = arg;
      client.wrapped_callback_arg = wrapped;
      client.next_pump_us = 0;
      client.driver = driver;
      client.levels.Register(check_mix_ && cvars::waw_voice_sync);
      client.in_use = true;
    }
  }

  return true;
}

void AudioSystem::Pause() {
  if (paused_) {
    return;
  }
  paused_ = true;

  pending_work_event_->Set();
  pause_fence_.Wait();

  xma_decoder_->Pause();
}

void AudioSystem::Resume() {
  if (!paused_) {
    return;
  }
  paused_ = false;

  resume_event_->Set();

  xma_decoder_->Resume();
}

}  // namespace apu
}  // namespace xe
