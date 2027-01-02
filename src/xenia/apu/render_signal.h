/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_RENDER_SIGNAL_H_
#define XENIA_APU_RENDER_SIGNAL_H_

#include <cstdint>
#include <cstring>

namespace xe::apu {

// Runs only on the submitter, never on an XAudio2 callback thread. No PCM
// is retained. The caller owns both the current and previous ring slots.
class RenderSignal {
 public:
  static constexpr unsigned kFrames = 256;
  static constexpr unsigned kChannels = 6;
  struct Stats {
    uint32_t packets = 0, silent = 0, repeated = 0, invalid = 0;
    uint32_t over = 0, jumps = 0, edges = 0, active = 0;
    double energy = 0, internal_delta = 0, edge_delta = 0;
    uint32_t adjacent = 0, seams = 0;
  };

  static uint32_t AbsBits(float value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word & 0x7FFFFFFFu;
  }

  // Interleaved FL FR FC LFE BL BR after byte swapping. Check the input
  // BEFORE mixing. An invalid input must not poison the other channels.
  // Inspect IEEE bits even in a fast-math build. Avoid changing valid
  // multichannel audio. Discard non-finite values and bound gross outliers.
  void Prepare(float* data, bool stereo) {
    bool active = false;
    for (unsigned n = 0; n < kFrames; ++n) {
      auto* p = data + n * kChannels;
      for (unsigned c = 0; c < kChannels; ++c) {
        const uint32_t a = AbsBits(p[c]);
        if (a >= 0x7F800000u) {
          ++pending_.invalid;
          p[c] = 0.0f;
          continue;
        }
        if (a > 0x3F800000u) {
          ++pending_.over;
          if (a > 0x40800000u) p[c] = p[c] > 0 ? 1.0f : -1.0f;
        }
        active |= a > 0x37800000u;  // 2^-16
      }
      if (stereo) {
        // Fixed, symmetric coefficients with headroom for correlated
        // channels. Read all inputs before packing two outputs in place.
        const float common = (p[2] * 0.25f) + (p[3] * 0.125f);
        const float left = p[0] * 0.375f + p[4] * 0.25f + common;
        const float right = p[1] * 0.375f + p[5] * 0.25f + common;
        data[n * 2] = Limit(left);
        data[n * 2 + 1] = Limit(right);
      }
    }
    ++pending_.packets;
    if (!active) ++pending_.silent;
  }

  void Observe(const float* data, const float* previous, unsigned channels) {
    const unsigned count = kFrames * channels;
    if (previous) {
      if (std::memcmp(data, previous, count * sizeof(float)) == 0 &&
          !Quiet(data, count)) {
        ++pending_.repeated;
      }
      if (Jump(data, previous + count - channels)) ++pending_.edges;
    }
    if (previous) {
      pending_.edge_delta += Difference(data, previous + count - channels);
      ++pending_.seams;
    }
    for (unsigned i = 0; i < count; i += channels) {
      if (i) {
        pending_.internal_delta += Difference(data + i, data + i - channels);
        ++pending_.adjacent;
      }
      pending_.energy += data[i] * data[i] + data[i + 1] * data[i + 1];
      pending_.active += AbsBits(data[i]) > 0x37800000u ||
                         AbsBits(data[i + 1]) > 0x37800000u;
      if (i && Jump(data + i, data + i - channels)) ++pending_.jumps;
    }
  }

  void Commit() {
    totals_.packets += pending_.packets;
    totals_.silent += pending_.silent;
    totals_.repeated += pending_.repeated;
    totals_.invalid += pending_.invalid;
    totals_.over += pending_.over;
    totals_.jumps += pending_.jumps;
    totals_.edges += pending_.edges;
    totals_.active += pending_.active;
    totals_.energy += pending_.energy;
    totals_.internal_delta += pending_.internal_delta;
    totals_.edge_delta += pending_.edge_delta;
    totals_.adjacent += pending_.adjacent;
    totals_.seams += pending_.seams;
    pending_ = {};
  }
  void Discard() { pending_ = {}; }
  Stats Take() {
    const Stats s = totals_;
    totals_ = {};
    return s;
  }

 private:
  static float Difference(const float* a, const float* b) {
    const float l = a[0] - b[0], r = a[1] - b[1];
    return l * l + r * r;
  }
  static float Limit(float a) { return a < -1 ? -1 : a > 1 ? 1 : a; }
  static bool Quiet(const float* data, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
      if (AbsBits(data[i]) > 0x37800000u) return false;
    }
    return true;
  }
  static bool Jump(const float* a, const float* b) {
    return AbsBits(a[0] - b[0]) > 0x3F000000u ||
           AbsBits(a[1] - b[1]) > 0x3F000000u;
  }
  Stats pending_{}, totals_{};
};

}  // namespace xe::apu

#endif  // XENIA_APU_RENDER_SIGNAL_H_
