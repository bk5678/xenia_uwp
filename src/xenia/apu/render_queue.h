/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_RENDER_QUEUE_H_
#define XENIA_APU_RENDER_QUEUE_H_

#include <atomic>
#include <cstdint>

namespace xe {
namespace apu {

// A registered 48 kHz client renders 256 samples per callback. The host mixer
// consumes several of these at once. Let the real playback cursor set the
// amount of work to request, without changing the samples or playback ratio.
class RenderQueue {
 public:
  static uint32_t Target(uint32_t title, int32_t frames) {
    if (title != 0x4156081C || frames < 6 || frames > 24) {
      return 0;
    }
    return static_cast<uint32_t>(frames);
  }

  // One instance per driver. Configure before publishing the client.
  void Configure(uint32_t target) {
    if (target >= 6 && target <= 24) {
      limit_ = target;
      target_ = limit_ < 12 ? limit_ : 12;
      prime_ = limit_ < 8 ? limit_ : 8;
    }
  }
  bool active() const { return target_ != 0; }
  uint32_t target() const { return target_; }
  uint32_t prime() const { return prime_; }

  // These three methods also run on the XAudio2 thread. Never log, allocate,
  // touch guest state or take a lock on that thread.
  void Completed() noexcept {
    completed_.fetch_add(1, std::memory_order_relaxed);
  }
  void ProcessingPass(uint32_t bytes_required) noexcept {
    if (bytes_required && started_.load(std::memory_order_relaxed)) {
      starved_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  void VoiceError() noexcept {
    errors_.fetch_add(1, std::memory_order_relaxed);
  }

  struct Request {
    uint64_t delay_us;
    bool pump;
  };

  // All remaining operations are serialized by the audio system. The counter
  // difference is unsigned to support wraparound in long-running clients.
  uint32_t depth() const {
    return submitted_ - completed_.load(std::memory_order_relaxed);
  }

  // Call on the worker at wake-up, with the client still registered.
  // If the guest mixes asynchronously it may submit during the timed wait.
  // Sampling here also avoids spending a deadline on an interrupted wait.
  bool Schedule(uint64_t nominal_us, uint64_t now_us, uint64_t& due_us) {
    // A shortened wait must always be followed by a normally paced request.
    // Re-selecting a client after an interrupted wait cannot rearm it.
    if (refill_cooldown_) --refill_cooldown_;
    const uint64_t late = due_us && now_us > due_us ? now_us - due_us : 0;
    const auto before = observed_;
    const Request request = Plan(nominal_us, late);
    // At normal depth keep a small wake-up delay from becoming a permanent
    // drift in the mix clock. A below-target Plan already accounts for it.
    // Limit the correction to one half interval, once, with fresh audio.
    if (late && late < nominal_us && request.delay_us >= nominal_us &&
        request.pump && observed_ != before && depth() <= target_ + 1) {
      now_us -= late < nominal_us / 2 ? late : nominal_us / 2;
    }
    due_us = (due_us > now_us ? due_us : now_us) + request.delay_us;
    urgent_ = request.pump && observed_ != before &&
              started_.load(std::memory_order_relaxed) &&
              depth() < (urgent_ ? 9u : 5u);
    return request.pump;
  }

  bool urgent() const { return urgent_; }

  // Called under the render lock on the selected worker client. If an
  // urgent callback delivered a new packet and there is still very little
  // audio, avoid one more timed wait. Cap the saved wait at one short
  // interval. Never borrow time from a future deadline or replay old work.
  bool TryRefill(uint64_t now_us, uint64_t slack_us, uint64_t& due_us) {
    if (!urgent_ || refill_cooldown_ || submitted_ - observed_ != 1 ||
        now_us >= due_us || due_us - now_us <= slack_us ||
        due_us - now_us - slack_us > nominal_us_ * 3 / 10 ||
        last_us_ > now_us || now_us - last_us_ >= nominal_us_) {
      return false;
    }
    // Limit extra work during recovery by actual mixer progress.
    const auto completed = completed_.load(std::memory_order_relaxed);
    if (submitted_ - completed > 5 || completed == at_refill_) {
      return false;
    }
    at_refill_ = completed;
    refill_cooldown_ = 2;
    ++refills_;
    due_us = now_us;
    return true;
  }

  Request Plan(uint64_t nominal_us, uint64_t late_us = 0) {
    if (!active()) return {nominal_us, true};
    nominal_us_ = nominal_us ? nominal_us : 1;
    ++decisions_;
    if (late_us > max_late_us_) max_late_us_ = late_us;
    const auto queued = depth();
    if (queued >= target_ + 4) {
      ++held_;
      return {nominal_us, false};
    }
    // A guest may signal another thread to submit audio. Wait for evidence
    // of a new buffer before speeding up. Never spin on a missing submission.
    if (observed_ == submitted_) {
      ++unanswered_;
      return {nominal_us, true};
    }
    observed_ = submitted_;
    int percent = 100;
    if (queued < target_) {
      const auto deficit = target_ - queued;
      const uint32_t steps = started_.load(std::memory_order_relaxed) ? 7 : 4;
      percent -= 10 * static_cast<int>(deficit < steps ? deficit : steps);
      // Once the voice is playing, a nearly empty queue can run out in one
      // mixer pass. Advance only after a real submission. This is scheduling
      // headroom, never a change in the sample clock or frequency ratio.
      if (queued <= 4 && started_.load(std::memory_order_relaxed)) {
        percent = 30;
        ++rescues_;
      }
    } else if (queued > target_ + 1) {
      percent += 10 * static_cast<int>(queued - target_ - 1);
    }
    // At most one callback per iteration, with no unbounded catch-up after
    // suspend, loading screens, or CPU contention.
    const uint64_t delay = nominal_us * static_cast<uint64_t>(percent) / 100;
    // Only the first request after a confirmed submission is eligible.
    // While under target, forgive at most half of this shortened interval.
    // Never accumulate debt through missing guest submissions or suspend.
    if (percent < 100 && late_us && late_us / nominal_us_ < 2) {
      uint64_t cap = delay / 2;
      const uint64_t floor = nominal_us * 3 / 10;
      if (cap > delay - floor) cap = delay - floor;
      const uint64_t credit = late_us < cap ? late_us : cap;
      return {delay > credit ? delay - credit : 1, true};
    }
    return {delay ? delay : 1, true};
  }

  // Query depth before queueing the packet. Distinguish a near miss (zero
  // queued here) from XAudio2 actually needing more bytes during a pass.
  bool Submitted(uint32_t queued_before, uint64_t now_us) {
    if (!active()) return false;
    ++submitted_;
    if (submitted_ == prime_ && !started_.load(std::memory_order_relaxed)) {
      started_.store(true, std::memory_order_relaxed);
      report_start_us_ = last_us_ = now_us;
      return true;
    }
    if (submitted_ > prime_ || started_.load(std::memory_order_relaxed)) {
      if (!queued_before) ++empty_;
      ++samples_;
      sum_ += queued_before;
      if (queued_before < low_) low_ = queued_before;
      if (queued_before > high_) high_ = queued_before;
      if (last_us_ && now_us >= last_us_ && now_us - last_us_ > gap_us_) {
        gap_us_ = now_us - last_us_;
      }
      if (last_us_ && now_us >= last_us_) {
        Adapt(now_us - last_us_, queued_before, now_us);
      }
      last_us_ = now_us;
    }
    return false;
  }

  struct Stats {
    uint32_t frames, low, high, avg_x100, empty, starved, errors, held;
    uint64_t max_gap_us, elapsed_us, max_late_us;
    uint32_t decisions, unanswered, rescues, refills;
  };

  bool TakeStats(Stats& out) {
    if (samples_ < 1024) return false;
    out = {samples_, low_, high_, sum_ * 100 / samples_, empty_,
           starved_.exchange(0, std::memory_order_relaxed),
           errors_.exchange(0, std::memory_order_relaxed), held_, gap_us_,
           last_us_ >= report_start_us_ ? last_us_ - report_start_us_ : 0,
           max_late_us_, decisions_, unanswered_, rescues_, refills_};
    report_start_us_ = last_us_;
    max_late_us_ = 0;
    decisions_ = unanswered_ = rescues_ = refills_ = 0;
    samples_ = sum_ = high_ = empty_ = held_ = 0;
    low_ = UINT32_MAX;
    gap_us_ = 0;
    return true;
  }

 private:
  // Keep the lead short during normal playback. Grow it after real gaps
  // including the mixer pass and scheduling margin. Ignore suspend-length
  // gaps, and ease back down once callbacks have settled. Recover the
  // extra lead for exceptional delays faster than the normal reserve.
  void Adapt(uint64_t gap, uint32_t queued, uint64_t now) {
    if (gap > 250000) return;
    const uint32_t floor = limit_ < 12 ? limit_ : 12;
    const auto need = 4 + static_cast<uint32_t>(
        (gap + nominal_us_ - 1) / nominal_us_);
    // Low queue depth can be caused by several small delays even when no
    // individual callback misses a full mixer interval. Rebuild the lead
    // before the last packet is requested, and let it decay after the burst.
    if (need >= target_ || queued <= 3) {
      auto next = need;
      if (queued <= 3 && next < target_ + 2) next = target_ + 2;
      target_ = next < limit_ ? next : limit_;
      decay_us_ = now + (target_ > 16 ? 3500000 : 6000000);
    } else if (target_ > floor && now >= decay_us_) {
      --target_;
      decay_us_ = now + (target_ > 16 ? 350000 : 750000);
    }
  }

  uint64_t nominal_us_ = 5333, decay_us_ = 0;
  uint32_t limit_ = 0, target_ = 0, prime_ = 0;
  uint32_t submitted_ = 0, observed_ = 0;
  uint32_t samples_ = 0, sum_ = 0, low_ = UINT32_MAX, high_ = 0;
  uint32_t empty_ = 0, held_ = 0;
  uint64_t gap_us_ = 0, last_us_ = 0;
  bool urgent_ = false;
  uint32_t at_refill_ = 0;
  uint32_t refill_cooldown_ = 0, refills_ = 0;
  uint64_t report_start_us_ = 0, max_late_us_ = 0;
  uint32_t decisions_ = 0, unanswered_ = 0, rescues_ = 0;
  std::atomic<uint32_t> completed_{0}, starved_{0}, errors_{0};
  std::atomic<bool> started_{false};
};

}  // namespace apu
}  // namespace xe

#endif  // XENIA_APU_RENDER_QUEUE_H_
