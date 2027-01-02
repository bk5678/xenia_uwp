/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_GEOMETRY_UPLOAD_H_
#define XENIA_GPU_GEOMETRY_UPLOAD_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

#include "xenia/base/platform.h"

namespace xe::gpu {

// Only consider previously demanded, CPU-invalidated geometry for an adjacent
// copy. History is a hint, never evidence that a page is valid or resident.
// Page numbers are for a 512 MiB buffer with 4 KiB system pages.
class GeometryUpload {
 public:
  static constexpr uint32_t kBlocks = 2048;
  struct Span {
    uint32_t first;
    uint32_t last;
    bool operator==(const Span&) const = default;
  };

  // Begin and Reset are called on the command thread with the global lock.
  struct WindowStats {
    uint32_t frames = 0, requests = 0, crossing = 0, missing = 0;
    uint32_t stale = 0, cooling = 0, hits = 0, pages = 0;
  };

  WindowStats TakeWindows() {
    auto result = windows_;
    windows_ = {};
    return result;
  }

  void Begin(bool enabled, bool extend = false) {
    extend_ = enabled && extend;
    if (extend_) ++windows_.frames;
    budget_ = 128;

    if (enabled_ != enabled) {
      Reset();
      enabled_ = enabled;
    }
    ++frame_;
  }
  void Reset() {
    history_.fill({});
    faults_.fill({});
  }
  bool enabled() const { return enabled_; }

  // The command thread records the pages actually requested by geometry,
  // including hits on grouped uploads. Never count prefetched bytes as demand.
  void Observe(uint32_t first, uint32_t last) {
    if (!enabled_ || last < first || (last >> 6) >= kBlocks) return;
    if (last - first >= 16) {
      // A long vertex descriptor can share a sector with the next draw.
      // Its two edges are genuine demand. Never walk a large descriptor.
      if (extend_) {
        Record(first, first | 15u);
        Record(last & ~15u, last);
      }
      return;
    }
    if ((first >> 4) != (last >> 4)) {
      Record(first, first | 15u);
      first = last & ~15u;
    }
    Record(first, last);
  }

  // The draw batch already checked the buffer bounds. Keep the common
  // single-sector update local without entering the frame-change code.
  XE_FORCEINLINE void ObserveChecked(uint32_t first, uint32_t last) {
    if (!enabled_) return;
    if ((first >> 4) != (last >> 4)) {
      Observe(first, last);
      return;
    }
    auto& h = history_[first >> 4];
    if (h.frame != frame_) {
      Record(first, last);
      return;
    }
    RecordMask(h.current, h.split, SectorMask(first, last));
  }

 private:
  static void RecordMask(uint16_t& current, bool& split, uint16_t requested) {
    // A single three-page request is already one upload. Only learn a
    // short run when separate requests actually extend its footprint.
    if (current && (requested & ~current)) split = true;
    current |= requested;
  }

  // A four-way ring can fill four sectors in the same 64-page word.
  // Demand in a different sector must not erase the other three histories.
  void Record(uint32_t first, uint32_t last) {
    History& h = history_[first >> 4];
    if (h.frame != frame_) {
      if (frame_ - h.frame <= 4) {
        // Validate speculative *extra* pages against actual requests. A
        // partial draw, camera cut or alternating producer can otherwise
        // cause the same unused data to be uploaded on every appearance.
        if (h.predicted && 2 * std::popcount(uint16_t(h.predicted & h.current)) <
                               std::popcount(h.predicted)) {
          h.delay = uint8_t(std::min(128u, std::max(8u, 2u * h.delay)));
          h.cooldown = h.delay;
        } else if (h.cooldown) {
          --h.cooldown;
        } else if (h.predicted) {
          h.delay = uint8_t(h.delay / 2);
        }
        const bool same = h.current == h.prior;
        h.split_history = uint8_t((same ? h.split_history << 1 : 0) |
                                  int(h.split));
        if (h.prior && !same) {
          h.variable = 4;
        } else if (h.variable) {
          --h.variable;
        }
        h.stable = h.pair & h.current;
        h.pair = h.prior & h.current;
        h.prior = h.current;
      } else {
        h = {};
      }
      h.split = false;
      h.predicted = h.current = 0;
      h.frame = frame_;
    }
    RecordMask(h.current, h.split, SectorMask(first, last));
  }

 public:
  // Only under the global lock. Exact notifications, including heap changes,
  // and GPU writes remove pages from consideration. A second CPU write after
  // grouping in this frame indicates interleaved producers. Back off.
  void Invalidate(uint32_t first, uint32_t last, uint64_t valid, bool exact) {
    if (!enabled_ || first > last || (last >> 6) >= kBlocks) return;
    if (exact || (first >> 6) != (last >> 6)) {
      for (uint32_t i = first >> 6; i <= (last >> 6); ++i) faults_[i] = {};
      return;
    }
    Fault& f = faults_[first >> 6];
    // A conflict only affects previously grouped sectors written again
    // this frame. Retain a conservative whole-word fallback while learning
    // the layout, including during camera cuts and changing footprints.
    if (f.grouped && f.batch_frame == frame_) {
      const uint32_t first_sector = (first & 63) >> 4;
      const uint32_t last_sector = (last & 63) >> 4;
      const uint8_t touched = uint8_t((0xFu << first_sector) &
                                      (0xFu >> (3 - last_sector)));
      if (f.uncertain || (f.grouped & touched)) {
        f.cooling = true;
        f.conflict = frame_;
        f.grouped = 0;
      }
    } else {
      f.grouped = 0;
    }
    uint64_t revoked = valid & Mask(first, last);
    if (frame_ != f.frame) f.revoked = 0;
    f.revoked |= revoked;
    f.frame = frame_;
  }

  // Caller holds the global lock through the upload. Only one invalid run,
  // already fully allocated on the GPU, and never cross an aligned 64 KiB
  // window. The caller verifies current physical access over the full span.
  Span Plan(Span request, uint64_t valid, uint64_t gpu_written) {
    Span normal = Standard(request, valid, gpu_written);
    if (!extend_ || normal != request || !budget_) return normal;

    // A rotating buffer often needs a different partition of the same
    // allocation every frame. Only recover neighbouring bytes inside a
    // previously requested AND CPU-revoked part of that same 64 KiB sector.
    // Never grow across a live page, GPU output or a protection boundary.
    const uint32_t a = request.first, b = request.last;
    ++windows_.requests;
    if (a > b || (b >> 6) >= kBlocks || (a >> 4) != (b >> 4)) {
      ++windows_.crossing;
      return request;
    }
    History& h = history_[a >> 4];
    const Fault& f = faults_[a >> 6];
    if (h.frame != frame_ || !h.prior) {
      ++windows_.missing;
      return request;
    }
    if (frame_ - f.frame > 2) {
      ++windows_.stale;
      return request;
    }
    if (f.cooling || h.cooldown || (h.predicted && h.variable)) {
      ++windows_.cooling;
      return request;
    }
    const uint64_t previous = uint64_t(h.prior) << (a & 48u);
    const uint64_t available = f.revoked & previous & ~(valid | gpu_written);
    const uint64_t wanted = Mask(a, b);
    if ((wanted & (valid | gpu_written)) || !(wanted & f.revoked))
      return request;
    // Only the extras need a prediction. Demand itself can move into a
    // new page. Follow increasing addresses first for DMA index streams.
    const uint64_t combined = available | wanted;
    const uint32_t right = std::countr_one(combined >> (b & 63)) - 1;
    const uint32_t left = std::countl_one(combined << (63 - (a & 63))) - 1;
    const uint32_t limit = std::min(budget_, h.stable == h.prior ? 8u : 4u);
    const uint32_t after = std::min(right, limit);
    const uint32_t before = std::min(left, limit - after);
    if (!before && !after) return request;
    // Reserve a cap even when access checks later refuse or shorten a
    // proposal. WAW_TRANSFER reports the actual committed copies.
    budget_ -= before + after;
    ++windows_.hits;
    windows_.pages += before + after;
    return {a - before, b + after};
  }

 private:
  Span Standard(Span request, uint64_t valid, uint64_t gpu_written) {
    const uint32_t a = request.first;
    const uint32_t b = request.last;
    if (!enabled_ || b < a || b - a >= 8 || (a >> 4) != (b >> 4) ||
        (a >> 6) >= kBlocks) return request;
    const History& h = history_[a >> 4];
    Fault& f = faults_[a >> 6];
    if (h.frame != frame_ || frame_ - f.frame > 1 || !h.prior) return request;
    if (f.cooling) {
      if (frame_ - f.conflict < 12) return request;
      f.cooling = false;
    }
    // Rotating buffers often have a different tail in every frame. Use
    // only the previous actual geometry footprint, with a conservative
    // three-visit intersection after speculative pages go unused.
    const uint16_t demand = h.cooldown ? h.stable : h.prior;
    // A stable sector can have only two or three revoked pages left
    // after selective write invalidation, even if the geometry uses a
    // larger range overall. Group that short run only after three actual
    // split requests. Valid and GPU-owned neighbours still break the run.
    const bool split = !h.cooldown && (h.split_history & 7) == 7 &&
                       h.stable == h.prior;
    if (!split && std::popcount(demand) < (h.cooldown ? 8 : 4)) return request;
    const uint64_t mask = (uint64_t(demand) << (a & 48)) &
                          f.revoked & ~(valid | gpu_written);
    const uint64_t wanted = Mask(a, b);
    if ((mask & wanted) != wanted) return request;
    const uint32_t before = std::countl_one(mask << (63 - (a & 63)));
    const uint32_t after = std::countr_one(mask >> (b & 63));
    const uint32_t min_width = split ? 2u : (h.cooldown ? 3u : 4u);
    // before and after both include one endpoint. Count the interior of
    // a multi-page request as well. An exact hit adds no predicted pages.
    if (before + after == 2 || (b - a) + before + after - 1 < min_width)
      return request;
    return {a + 1 - before, b + after - 1};
  }

 public:
  // Only the command thread commits a planned range. Never count demand
  // already seen in this frame as a successful prediction.
  void Commit(Span requested, Span installed) {
    History& h = history_[installed.first >> 4];
    if (!h.cooldown) {
      h.predicted |= SectorMask(installed.first, installed.last) &
                     ~(SectorMask(requested.first, requested.last) | h.current);
    }
    Fault& f = faults_[installed.first >> 6];
    if (f.batch_frame != frame_) {
      f.batch_frame = frame_;
      f.grouped = 0;
      f.uncertain = false;
    }
    f.grouped |= uint8_t(1u << ((installed.first & 63) >> 4));
    f.uncertain =
        f.uncertain || h.variable || !h.stable || h.stable != h.prior;
  }

 private:
  static uint64_t Mask(uint32_t first, uint32_t last) {
    return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  }
  static uint16_t SectorMask(uint32_t first, uint32_t last) {
    return uint16_t((0xFFFFu << (first & 15)) & (0xFFFFu >> (15 - (last & 15))));
  }
  struct History {
    uint16_t prior = 0, current = 0, pair = 0, stable = 0, predicted = 0;
    uint8_t cooldown = 0, delay = 0, split_history = 0;
    uint8_t variable = 0;
    bool split = false;
    uint32_t frame = 0;
  };
  struct Fault {
    uint64_t revoked = 0;
    uint32_t frame = 0, batch_frame = 0, conflict = 0;
    uint8_t grouped = 0;
    bool uncertain = false, cooling = false;
  };
  std::array<History, kBlocks * 4> history_{};
  std::array<Fault, kBlocks> faults_{};
  uint32_t frame_ = 0;
  uint32_t budget_ = 0;
  WindowStats windows_{};
  bool extend_ = false;
  bool enabled_ = false;
};
}  // namespace xe::gpu

#endif  // XENIA_GPU_GEOMETRY_UPLOAD_H_
