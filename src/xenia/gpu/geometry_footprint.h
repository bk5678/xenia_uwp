/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_GEOMETRY_FOOTPRINT_H_
#define XENIA_GPU_GEOMETRY_FOOTPRINT_H_

#include <cstdint>

#include "xenia/base/platform.h"
#include "xenia/gpu/draw_stream.h"
#include "xenia/gpu/geometry_upload.h"
#include "xenia/gpu/shared_page_validity.h"

namespace xe::gpu {

// Command-thread only, 4 KiB pages. A successful snapshot proves whole pages,
// so adjacent small index lists often need no more page table lookups, even
// when none of their addresses or sizes are equal. Changes to ANY pages
// revoke all proofs through PageReadEpoch. No writes to the page table here.
class GeometryFootprint {
 public:
  static constexpr uint32_t kSlots = 8;
  static constexpr uint32_t kWords = 1u << 27;
  static constexpr uint32_t kShift = 10;
  static constexpr uint32_t kPage = 1u << kShift;
  struct Counts {
    uint64_t probes = 0;
    uint64_t reused = 0;
    uint64_t bypassed = 0;
  };

  void Begin(bool enabled) {
    enabled_ = enabled;
    stamp_ = UINT64_MAX;
    if (!enabled || !backoff_) {
      misses_ = hits_ = 0;
    } else {
      --backoff_;
    }
    if (!enabled) backoff_ = 0;
  }
  bool enabled() const { return enabled_; }
  bool active() const { return enabled_ && !backoff_; }

  // Precondition: an even opening epoch, sparse blocks of at least one
  // system page and 2 to kSlots inputs. The caller MUST close the same
  // epoch before using a result. Never publish a partial proof.
  XE_FORCEINLINE bool Validate(
      const uint32_t* offsets, const uint32_t* sizes, uint32_t count,
      uint64_t stamp, uint64_t* valid, GeometryUpload& history, Counts& stats,
      const uint64_t* sparse, uint32_t sparse_shift) {
    if (backoff_) {
      if (sparse_shift == UINT32_MAX) {
        return Check<false, false>(offsets, sizes, count, stamp, valid,
                                   history, nullptr, 0);
      }
      return Check<true, false>(offsets, sizes, count, stamp, valid, history,
                                sparse, sparse_shift);
    }
    stats.probes += count;
    if (stamp == stamp_ && count == used_ && Fits(offsets, sizes, count)) {
      stats.reused += count;
      hits_ += count;
      return true;
    }
    used_ = 0;
    if ((misses_ += count) >= 128) {
      if (hits_ < misses_) {
        backoff_ = 8;
        ++stats.bypassed;
      }
      misses_ = hits_ = 0;
    }
    if (sparse_shift == UINT32_MAX) {
      return Check<false, true>(offsets, sizes, count, stamp, valid, history,
                                nullptr, 0);
    }
    return Check<true, true>(offsets, sizes, count, stamp, valid, history,
                             sparse, sparse_shift);
  }

 private:
  template <bool Sparse, bool Track>
  bool Check(const uint32_t* offsets, const uint32_t* sizes, uint32_t count,
             uint64_t stamp, uint64_t* valid, GeometryUpload& history,
             const uint64_t* sparse, uint32_t sparse_shift) {
    bool tracked = true;
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t start = offsets[i], length = sizes[i];
      if (start >= kWords || length - 1 >= kWords - start) return false;
      const uint32_t first = start >> kShift;
      const uint32_t last = (start + length - 1) >> kShift;
      if (last - first >= 2048) return false;
      if constexpr (Sparse) {
        if (!ResidentInOneWord(sparse, (first << 12) >> sparse_shift,
                               (last << 12) >> sparse_shift)) return false;
      }
      history.ObserveChecked(first, last);
      if (!SharedPageValidity::CoversSpan(valid, first, last)) return false;
      // Observe ignores requests larger than 16 pages. A subsequent
      // narrower use of those pages must still go through Observe.
      if constexpr (Track) {
        tracked &= last - first < 16;
        slots_[i] = {first << kShift, (last - first + 1) << kShift};
      }
    }
    if constexpr (Track) {
      stamp_ = stamp;
      used_ = tracked ? count : 0;
    }
    return true;
  }

  XE_FORCEINLINE bool Fits(const uint32_t* offsets, const uint32_t* sizes,
                           uint32_t count) const {
    auto inside = [&](uint32_t i) {
      const uint32_t delta = offsets[i] - slots_[i].base;
      // delta underflows for addresses below base, as does sizes[i]-1
      // for a zero size. Neither end address may wrap.
      return delta < slots_[i].words &&
             sizes[i] - 1 < slots_[i].words - delta;
    };
    if (!inside(0) || !inside(1)) return false;
    for (uint32_t i = 2; i < count; ++i) {
      if (!inside(i)) return false;
    }
    return true;
  }
  struct Slot {
    uint32_t base;
    uint32_t words;
  };
  Slot slots_[kSlots]{};
  uint64_t stamp_ = UINT64_MAX;
  uint32_t used_ = 0;
  uint32_t misses_ = 0, hits_ = 0, backoff_ = 0;
  bool enabled_ = false;
};

}  // namespace xe::gpu
#endif  // XENIA_GPU_GEOMETRY_FOOTPRINT_H_
