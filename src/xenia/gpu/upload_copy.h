/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_UPLOAD_COPY_H_
#define XENIA_GPU_UPLOAD_COPY_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace xe::gpu {

// This is for mapped D3D upload buffers only. The caller still checks both
// endpoints, installs all normal watches, and records the original copy.
// Compare one real transfer at a time. Do not duplicate, skip, or reorder it.
class UploadCopy {
 public:
  static constexpr uint32_t kPage = 4096;
  static constexpr uint32_t kClasses = 16;
  static constexpr uint32_t kSamples = 64;

  struct Stats {
    uint32_t eligible = 0, streamed = 0;
    uint32_t eligible_pages = 0, streamed_pages = 0;
    uint32_t sampled[2] = {}, timed_pages[2] = {};
    uint64_t ns[2] = {};
    uint32_t decisions = 0, wins = 0;
    uint64_t median_old = 0, median_new = 0;
    uint32_t skipped = 0;
  };

  // No per-copy random sampling or clocks outside the opted-in title.
  void Begin(uint64_t session, bool enabled) {
    if (session_ != session || enabled_ != enabled) {
      session_ = session;
      enabled_ = enabled;
      for (auto& bin : bins_) bin = {};
      stats_ = {};
    }
  }

  static bool Compatible(const void* dest, const void* source, size_t length) {
#if defined(_M_X64) || defined(__x86_64__)
    return length && length <= kPage * kClasses && !(length & (kPage - 1)) &&
           !((reinterpret_cast<uintptr_t>(dest) |
              reinterpret_cast<uintptr_t>(source)) & 63);
#else
    (void)dest;
    (void)source;
    (void)length;
    return false;
#endif
  }

  static void Linear(uint8_t* dest, const uint8_t* source, size_t length) {
#if defined(_M_X64) || defined(__x86_64__)
    // The generic AVX routine interleaves four pages on large copies.
    // Fill whole cache lines in order instead, including one-page copies.
    // Only prefetch bytes inside this exact, already validated range.
    for (size_t offset = 0; offset < length; offset += 128) {
      if (offset + 384 < length) {
        _mm_prefetch(reinterpret_cast<const char*>(source + offset + 384),
                     _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(source + offset + 448),
                     _MM_HINT_T0);
      }
      const auto* p = reinterpret_cast<const __m128i*>(source + offset);
      auto* q = reinterpret_cast<__m128i*>(dest + offset);
      const __m128i a = _mm_load_si128(p);
      const __m128i b = _mm_load_si128(p + 1);
      const __m128i c = _mm_load_si128(p + 2);
      const __m128i d = _mm_load_si128(p + 3);
      const __m128i e = _mm_load_si128(p + 4);
      const __m128i f = _mm_load_si128(p + 5);
      const __m128i g = _mm_load_si128(p + 6);
      const __m128i h = _mm_load_si128(p + 7);
      _mm_stream_si128(q, a);
      _mm_stream_si128(q + 1, b);
      _mm_stream_si128(q + 2, c);
      _mm_stream_si128(q + 3, d);
      _mm_stream_si128(q + 4, e);
      _mm_stream_si128(q + 5, f);
      _mm_stream_si128(q + 6, g);
      _mm_stream_si128(q + 7, h);
    }
    _mm_sfence();
#else
    (void)dest;
    (void)source;
    (void)length;
#endif
  }

  template <class Reference, class Now>
  void Copy(uint8_t* dest, const uint8_t* source, size_t bytes,
            Reference&& original, Now&& now) {
    if (!enabled_ || !Compatible(dest, source, bytes)) {
      original();
      return;
    }
    uint32_t pages = uint32_t(bytes / kPage);
    ++stats_.eligible;
    stats_.eligible_pages += pages;
    auto& trial = bins_[pages - 1];
    random_ = random_ * 1664525u + 1013904223u;
    const bool sample = (random_ >> 28) == 0;
    bool linear = trial.linear;
    if (sample) {
      // Balanced randomized pairs within exact size and title session.
      // Switching the order compensates for changing game workload.
      if (!trial.pending) trial.first = (random_ & 0x08000000u) != 0;
      linear = trial.first != trial.pending;
    }
    const int64_t before = sample ? now() : 0;
    if (linear) {
      Linear(dest, source, bytes);
    } else {
      original();
    }
    const int64_t after = sample ? now() : 0;
    if (linear) {
      ++stats_.streamed;
      stats_.streamed_pages += pages;
    }
    if (sample) {
      if (after <= before || before < 0) {
        ++stats_.skipped;
        return;
      }
      Record(trial, pages, linear, uint64_t(after - before));
    }
  }

  Stats Consume(uint32_t& mask) {
    mask = 0;
    for (uint32_t i = 0; i < kClasses; ++i) {
      mask |= uint32_t(bins_[i].linear) << i;
    }
    return std::exchange(stats_, {});
  }

 private:
  struct Bin {
    std::array<uint64_t, kSamples> elapsed[2] = {};
    uint32_t pairs = 0;
    bool linear = false, pending = false, first = false;
  };

  void Record(Bin& bin, uint32_t pages, bool linear, uint64_t ns) {
    const unsigned a = unsigned(linear);
    ++stats_.sampled[a];
    stats_.timed_pages[a] += pages;
    stats_.ns[a] += ns;
    bin.elapsed[a][bin.pairs] = ns;
    bin.pending = !bin.pending;
    if (bin.pending || ++bin.pairs < kSamples) return;
    uint64_t med[2];
    for (unsigned arm = 0; arm < 2; ++arm) {
      auto& times = bin.elapsed[arm];
      auto mid = times.begin() + kSamples / 2;
      std::nth_element(times.begin(), mid, times.end());
      med[arm] = *mid;
    }
    // Both medians refer to the same transfer length. Require a meaningful
    // margin. An inconclusive epoch returns that length to the original path.
    bin.linear = med[1] < med[0] - med[0] / 16;
    bin.pairs = 0;
    ++stats_.decisions;
    stats_.wins += uint32_t(bin.linear);
    stats_.median_old += med[0];
    stats_.median_new += med[1];
  }

  uint64_t session_ = 0;
  uint32_t random_ = 0x4B621D03u;
  bool enabled_ = false;
  std::array<Bin, kClasses> bins_{};
  Stats stats_{};
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_UPLOAD_COPY_H_
