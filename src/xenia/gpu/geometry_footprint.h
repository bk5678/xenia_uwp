/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_GEOMETRY_FOOTPRINT_H_
#define XENIA_GPU_GEOMETRY_FOOTPRINT_H_

#include <bit>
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
    uint64_t moving_indices = 0;
    uint64_t wide_hits = 0;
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
    // A moving DMA index list need not evict proof of every vertex
    // buffer. Re-read the changed index range in the same epoch, using
    // exactly the sparse allocation and page checks of the regular loop.
    if (stamp == stamp_ && count == used_ &&
        FitsVertices(offsets, sizes, count)) {
      const bool same_index = Inside(0, offsets[0], sizes[0]);
      if (!same_index) {
        if (sparse_shift == UINT32_MAX) {
          if (!CheckOne<false, true>(0, offsets[0], sizes[0], valid, history,
                                     nullptr, 0)) return false;
        } else if (!CheckOne<true, true>(0, offsets[0], sizes[0], valid,
                                         history, sparse, sparse_shift)) {
          return false;
        }
        ++stats.moving_indices;
      }
      // Observe deliberately ignores calls covering over 16 pages.
      // A shorter request INSIDE such a proof is new, real demand.
      // Keep recording that demand even though no page scan is needed.
      if (wide_) {
        uint32_t bits = wide_ & (same_index ? UINT32_MAX : ~1u);
        stats.wide_hits += bits != 0;
        while (bits) {
          const uint32_t i = uint32_t(std::countr_zero(bits));
          bits &= bits - 1;
          if (sizes[i] <= 16 * kPage) {
            history.ObserveChecked(offsets[i] >> kShift,
                                   (offsets[i] + sizes[i] - 1) >> kShift);
          }
        }
      }
      uint32_t saved = count - uint32_t(!same_index);
      stats.reused += saved;
      hits_ += saved;
      return true;
    }
    used_ = 0;
    wide_ = 0;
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
    for (uint32_t i = 0; i < count; ++i) {
      if (!CheckOne<Sparse, Track>(i, offsets[i], sizes[i], valid, history,
                                   sparse, sparse_shift)) return false;
    }
    if constexpr (Track) {
      stamp_ = stamp;
      used_ = count;
    }
    return true;
  }

  template <bool Sparse, bool Track>
  XE_FORCEINLINE bool CheckOne(uint32_t i, uint32_t start, uint32_t length,
                               uint64_t* valid, GeometryUpload& history,
                               const uint64_t* sparse, uint32_t sparse_shift) {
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
    if constexpr (Track) {
      const auto wide_bit = uint32_t(1) << i;
      wide_ = (wide_ & ~wide_bit) | (uint32_t(last - first >= 16) << i);
      slots_[i] = {first << kShift, (last - first + 1) << kShift};
    }
    return true;
  }

  XE_FORCEINLINE bool Inside(uint32_t i, uint32_t offset, uint32_t size) const {
    const uint32_t delta = offset - slots_[i].base;
    // Reject underflow below base, zero length and either end wrapping.
    return delta < slots_[i].words && size - 1 < slots_[i].words - delta;
  }
  XE_FORCEINLINE bool FitsVertices(const uint32_t* offsets,
                                   const uint32_t* sizes, uint32_t count) const {
    if (!Inside(1, offsets[1], sizes[1])) return false;
    for (uint32_t i = 2; i < count; ++i) {
      if (!Inside(i, offsets[i], sizes[i])) return false;
    }
    return true;
  }
  struct Slot {
    uint32_t base;
    uint32_t words;
  };
  Slot slots_[kSlots]{};
  uint64_t stamp_ = UINT64_MAX;
  uint32_t used_ = 0, wide_ = 0;
  uint32_t misses_ = 0, hits_ = 0, backoff_ = 0;
  bool enabled_ = false;
};

}  // namespace xe::gpu
#endif  // XENIA_GPU_GEOMETRY_FOOTPRINT_H_
