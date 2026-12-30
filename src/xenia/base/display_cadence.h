/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_BASE_DISPLAY_CADENCE_H_
#define XENIA_BASE_DISPLAY_CADENCE_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace xe::display {

// All time inputs are from steady_clock. No guest time scaling, submission
// reordering, frame dropping, or new waits. The limiter keeps its own absolute
// deadline and applies a bounded adjustment to the *next* tick only.
using Clock = std::chrono::steady_clock;
inline int64_t Ns(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             t.time_since_epoch()).count();
}
constexpr int64_t kTick = 1000000000 / 60;
constexpr int64_t kMaxAdjust = 60000;  // < 0.4% of a nominal refresh.
constexpr int64_t kStale = 1250000000;
constexpr double kTurn = 6.28318530717958647692;

// The presentation, command and interrupt threads may all be different.
// Each mailbox has one producer. Never stall any of them for a timestamp.
struct Mailbox {
  void Put(uint64_t session, int64_t ns) {
    owner.store(0, std::memory_order_release);
    time.store(ns, std::memory_order_release);
    owner.store(session, std::memory_order_release);
  }
  int64_t Get(uint64_t session) const {
    if (!session || owner.load(std::memory_order_acquire) != session) return 0;
    int64_t t = time.load(std::memory_order_acquire);
    return owner.load(std::memory_order_acquire) == session ? t : 0;
  }

 private:
  std::atomic<uint64_t> owner{0};
  std::atomic<int64_t> time{0};
};

struct Signals {
  Mailbox output, tick;
  void Set(uint64_t session, int64_t now, int64_t period) {
    adjust_.store(period - kTick, std::memory_order_release);
    updated_.Put(session, now);
  }
  int64_t Next(uint64_t session, int64_t deadline) {
    tick.Put(session, deadline);
    const int64_t t = updated_.Get(session);
    if (!t || t > deadline + kTick || deadline - t > kStale) return kTick;
    return kTick + std::clamp(adjust_.load(std::memory_order_acquire),
                              int64_t(0), kMaxAdjust);
  }

 private:
  std::atomic<int64_t> adjust_{0};
  Mailbox updated_;
};

inline Signals& Feedback() {
  static Signals signals;
  return signals;
}

inline double Wrap(double cycles) { return cycles - std::floor(cycles); }
inline double Error(double cycles) { return Wrap(cycles + 0.5) - 0.5; }
inline double Phase(int64_t ns) {
  // Reduce before converting to double, including after long system uptime.
  return double(((ns % 1000000000) * 60) % 1000000000) * 1.0e-9;
}

struct Vector {
  double x = 0, y = 0;
  void Add(double turns, double weight = 1) {
    x += std::cos(kTurn * turns) * weight;
    y += std::sin(kTurn * turns) * weight;
  }
  double Angle() const { return Wrap(std::atan2(y, x) / kTurn); }
  double Length() const { return std::sqrt(x * x + y * y); }
};

// The host may complete only every second or third refresh. Estimate the
// phase of its near-60 Hz pulse train without assuming one image per tick.
// Reject irregular delivery, time discontinuities and 60.000 Hz displays.
class PulseFit {
 public:
  void Clear() { *this = {}; }
  void Add(int64_t time, double phase) {
    if (size_) {
      const Point& previous = samples_[(next_ + kSize - 1) % kSize];
      const double elapsed = double(time - previous.time) * 1.0e-9;
      const double change = Error(phase - previous.turns);
      if (elapsed <= 0 || elapsed > 2.6 || std::abs(change) > 0.14 + elapsed*0.07) {
        Clear();
      } else {
        phase = previous.turns + change;
      }
    }
    samples_[next_] = {time, phase};
    next_ = (next_ + 1) % kSize;
    if (size_ < kSize) ++size_;
    valid_ = false;
    if (size_ < 13) return;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (unsigned i = 0; i < size_; ++i) {
      const double x = double(samples_[i].time - time) * 1.0e-9;
      const double y = samples_[i].turns - phase;
      sx += x; sy += y; sxx += x*x; sxy += x*y;
    }
    const double n = double(size_);
    const double denom = sxx * n - sx * sx;
    if (denom < n * n * 2.0) return;
    const double slope = (sxy * n - sx * sy) / denom;
    const double intercept = (sy - slope * sx) / n;
    double variance = 0;
    for (unsigned i = 0; i < size_; ++i) {
      const double x = double(samples_[i].time - time) * 1.0e-9;
      const double delta = samples_[i].turns - phase - intercept - slope*x;
      variance += delta * delta;
    }
    residual_ = std::sqrt(variance / n);
    if (slope < 0.035 || slope > 0.090 || residual_ > 0.054 ||
        std::abs(intercept) > 0.115) return;
    valid_ = true;
    drift_ = slope;
    origin_ = time;
    phase_ = Wrap(phase + intercept);
  }
  bool Good(int64_t now) const {
    return valid_ && now >= origin_ && now - origin_ < 2200000000LL;
  }
  double At(int64_t now) const {
    return Wrap(phase_ + drift_ * (double(now - origin_) * 1.0e-9));
  }
  double rate() const { return 60.0 - drift_; }
  double residual() const { return residual_; }

 private:
  struct Point { int64_t time; double turns; };
  static constexpr unsigned kSize = 32;
  std::array<Point, kSize> samples_{};
  unsigned size_ = 0, next_ = 0;
  int64_t origin_ = 0;
  double drift_ = 0, phase_ = 0, residual_ = 0;
  bool valid_ = false;
};

// Learn from entire 120-swap windows. For a nearly constant scene there
// must be a phase with both lower frame time and less time in queue calls.
// In the light front end one minimum may be a long way from the other:
// balance both, and never choose based on queue submission time alone.
class PhaseHistory {
 public:
  struct Point {
    double phase, ms, queue;
  };
  void Clear() { *this = {}; }
  void Add(Point sample) {
    observations_[index_] = sample;
    index_ = (index_ + 1) % kLimit;
    if (count_ < kLimit) ++count_;
  }
  unsigned count() const { return count_; }
  double mean_ms() const {
    double sum = 0;
    for (unsigned i = 0; i < count_; ++i) sum += observations_[i].ms;
    return count_ ? sum / count_ : 0;
  }
  bool Choose(bool light, double& target) const {
    if (count_ < (light ? 8u : 6u)) return false;
    // Center both regressions. Fitting the cross term matters when the
    // phase sweeps a little faster or slower than a multiple of our window.
    double cx = 0, cy = 0, xx = 0, xy = 0, yy = 0;
    double a = 0, b = 0, ax = 0, ay = 0, bx = 0, by = 0;
    for (unsigned i = 0; i < count_; ++i) {
      const Point& p = observations_[i];
      const double x = std::cos(kTurn * p.phase);
      const double y = std::sin(kTurn * p.phase);
      cx += x; cy += y; xx += x*x; xy += x*y; yy += y*y;
      a += p.ms; b += p.queue;
      ax += p.ms*x; ay += p.ms*y; bx += p.queue*x; by += p.queue*y;
    }
    const double n = count_;
    xx -= cx*cx/n; xy -= cx*cy/n; yy -= cy*cy/n;
    const double det = xx*yy - xy*xy;
    if (det < 0.135*n*n) return false;
    auto low = [&](double total, double x, double y) {
      x -= total*cx/n;
      y -= total*cy/n;
      return Vector{(xy*y - yy*x)/det, (xy*x - xx*y)/det};
    };
    const auto fast = low(a, ax, ay);
    const auto quiet = low(b, bx, by);
    if (fast.Length() < (light ? 0.14 : 0.5) ||
        quiet.Length() < (light ? 0.9 : 0.35)) return false;
    const double difference = Error(fast.Angle() - quiet.Angle());
    if (light ? (difference < 0.16 || difference > 0.49)
              : (std::abs(difference) > 0.15)) return false;
    target = Wrap(quiet.Angle() + difference*0.5);
    return true;
  }

 private:
  static constexpr unsigned kLimit = 24;
  std::array<Point, kLimit> observations_{};
  unsigned index_ = 0, count_ = 0;
};

class Cadence {
 public:
  struct Report {
    unsigned samples = 0, good = 0, adjusted = 0, locked = 0;
    unsigned source = 0;
    double hz = 0, residual = 0, phase = 0, target = 0;
    int64_t period = kTick;
    bool stopped = false;
  };
  void Reset() { *this = {}; }
  // Called on the graphics command thread once per guest swap. The
  // limiter never reads this controller's state directly.
  int64_t Observe(int64_t now, int64_t display, int64_t scheduled) {
    if (now <= 0 || now <= previous_ || (previous_ && now - previous_ > 3000000000LL)) {
      Reset();
      if (now <= 0) return kTick;
    }
    previous_ = now;
    if (!start_) start_ = now;
    const bool valid_tick = scheduled > 0 && scheduled <= now + 1000000 &&
                            now - scheduled < 80000000;
    if (display > last_host_ && display <= now && now - display <= 125000000) {
      last_host_ = display;
      const double a = Phase(display);
      pulses_.Add(a);
      center_ += display - start_;
      ++n_;
      if (valid_tick) {
        block_.Add(a - Phase(scheduled));
        if (!have_anchor_) opening_.Add(Phase(now - scheduled));
        ++report_.samples;
      }
    }
    if (now - start_ >= 950000000) {
      if (n_ >= 10 && pulses_.Length() >= n_*0.55) {
        fit_.Add(start_ + center_/n_, pulses_.Angle());
      }
      center_ = 0;
      n_ = 0;
      pulses_ = {};
      start_ = now;
    }
    if (!valid_tick || !last_host_ || now - last_host_ > 175000000 ||
        !fit_.Good(now) || stopped_) return kTick;
    ++report_.good;
    if (!chosen_ || !in_scene_ || !scene_start_ ||
        now - scene_start_ < 17000000000LL) return kTick;

    // If the display pulse moves later than our target, the guest clock
    // must move later too. Correct only a fraction of the phase error each
    // tick. A full correction in one tick would itself produce a stutter.
    const double delta = Error(fit_.At(now) - Phase(scheduled) - target_);
    const double nominal = 1.0e9 / fit_.rate();
    const double steer = std::clamp(delta, -0.24, 0.24) * 180000.0;
    const auto period = std::clamp(int64_t(nominal + steer + 0.5),
                                   kTick, kTick + kMaxAdjust);
    ++report_.adjusted;
    if (std::abs(delta) < 0.08) ++report_.locked;
    report_.period = period;
    return period;
  }

  // Use the existing per-window counters. Calibration always runs at the
  // original rate. Never train on the result of our own adjustment.
  Report Finish(uint64_t draws, double ms, double queue) {
    const double avg = double(draws)/120;
    const bool light = avg >= 10 && avg <= 160 && ms >= 15 && ms <= 22;
    const bool scene = avg >= 900;
    // Leave one full beat at the original cadence after first entering
    // gameplay. It provides a real control even after a long title screen.
    if (scene && !scene_start_) scene_start_ = previous_;
    const bool coherent = report_.samples >= 60 &&
                       block_.Length() >= 0.60 * report_.samples;
    const bool usable = coherent && queue >= 0 && queue <= 18;
    if (usable && !report_.adjusted && !stopped_) {
      const PhaseHistory::Point p{block_.Angle(), ms, queue};
      if (light) {
        menu_.Add(p);
        // Quick launches may not stay in the front end for a whole beat.
        // Keep the phase of a tightly synchronized opening swap train.
        // About seven ms of lead from this early pulse was near the
        // low-queue region of stationary One X runs. Treat it as a trial,
        // subordinate to either measured full-cycle minimum below.
        if (!have_anchor_ && report_.samples >= 90 &&
            opening_.Length() >= 0.84 * report_.samples) {
          anchor_ = Wrap(opening_.Angle() + 0.42);
          have_anchor_ = true;
        }
        double target;
        if (report_.good && menu_.Choose(true, target)) {
          target_ = target;
          chosen_ = 1;
        }
      } else if (scene && ms >= 16 && ms <= 50) {
        if (draws != steady_draws_) {
          still_.Clear();
          steady_draws_ = draws;
        }
        still_.Add(p);
        double target;
        if (report_.good && still_.Choose(false, target)) {
          target_ = target;
          chosen_ = 2;
          reference_ = still_.mean_ms();
          reference_draws_ = draws;
        }
      }
    }
    if (!chosen_ && scene && have_anchor_ && report_.good && !stopped_) {
      chosen_ = 3;
      target_ = anchor_;
    }
    if (!scene) {
      still_.Clear();
      steady_draws_ = 0;
    }
    if (!report_.adjusted && scene && still_.count() >= 4 &&
        steady_draws_ == draws && !stopped_) {
      reference_ = still_.mean_ms();
      reference_draws_ = draws;
    }
    if (report_.locked >= 95 && draws == reference_draws_ && reference_ > 0) {
      // A persistent increase in frame time in the same steady scene is
      // a reason to fall back even if the display pulses are coherent.
      if (ms > reference_ + 0.5) {
        if (++bad_ >= 3) stopped_ = true;
      } else {
        bad_ = 0;
      }
    } else {
      bad_ = 0;
    }
    in_scene_ = scene;
    report_.phase = report_.samples ? block_.Angle() : 0.0;
    report_.source = chosen_;
    report_.target = target_;
    report_.hz = fit_.Good(previous_) ? fit_.rate() : 0.0;
    report_.residual = fit_.residual();
    report_.stopped = stopped_;
    const Report result = report_;
    block_ = {};
    opening_ = {};
    report_ = {};
    return result;
  }

 private:
  PulseFit fit_;
  PhaseHistory menu_, still_;
  int64_t scene_start_ = 0;
  int64_t start_ = 0, previous_ = 0, center_ = 0, last_host_ = 0;
  Vector pulses_, block_, opening_;
  bool have_anchor_ = false;
  double anchor_ = 0;
  unsigned n_ = 0, chosen_ = 0, bad_ = 0;
  double target_ = 0, reference_ = 0;
  uint64_t steady_draws_ = 0, reference_draws_ = 0;
  bool in_scene_ = false, stopped_ = false;
  Report report_;
};

}  // namespace xe::display
#endif  // XENIA_BASE_DISPLAY_CADENCE_H_
