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
  void Begin(bool enabled) {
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
    if (!enabled_ || (first >> 6) != (last >> 6) || last < first ||
        (last >> 6) >= kBlocks || last - first >= 16) return;
    History& h = history_[first >> 6];
    if (h.frame != frame_) {
      if (frame_ - h.frame <= 4) {
        h.stable = h.pair & h.current;
        h.pair = h.prior & h.current;
        h.prior = h.current;
      } else {
        h.stable = h.pair = h.prior = 0;
      }
      h.current = 0;
      h.frame = frame_;
    }
    h.current |= Mask(first, last);
  }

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
    if (f.grouped && f.batch_frame == frame_) {
      f.cooling = true;
      f.conflict = frame_;
    }
    f.grouped = false;
    uint64_t revoked = valid & Mask(first, last);
    if (frame_ != f.frame) f.revoked = 0;
    f.revoked |= revoked;
    f.frame = frame_;
  }

  // Caller holds the global lock through the upload. Only one invalid run,
  // already fully allocated on the GPU, and never cross an aligned 64 KiB
  // window. The caller verifies current physical access over the full span.
  Span Plan(Span request, uint64_t valid, uint64_t gpu_written) {
    const uint32_t a = request.first;
    const uint32_t b = request.last;
    if (!enabled_ || b < a || b - a >= 8 || (a >> 4) != (b >> 4) ||
        (a >> 6) >= kBlocks) return request;
    const History& h = history_[a >> 6];
    Fault& f = faults_[a >> 6];
    if (h.frame != frame_ || frame_ - f.frame > 1 || !h.stable) return request;
    if (f.cooling) {
      if (frame_ - f.conflict < 12) return request;
      f.cooling = false;
    }
    const uint64_t sector = uint64_t(0xFFFF) << (a & 48);
    if (std::popcount(h.stable & sector) < 8) return request;
    const uint64_t mask =
        h.stable & f.revoked & ~(valid | gpu_written) & sector;
    const uint64_t wanted = Mask(a, b);
    if ((mask & wanted) != wanted) return request;
    const uint32_t before = std::countl_one(mask << (63 - (a & 63)));
    const uint32_t after = std::countr_one(mask >> (b & 63));
    if (before + after < 4) return request;
    return {a + 1 - before, b + after - 1};
  }

  void Commit(uint32_t first) {
    Fault& f = faults_[first >> 6];
    f.batch_frame = frame_;
    f.grouped = true;
  }

 private:
  static uint64_t Mask(uint32_t first, uint32_t last) {
    return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  }
  struct History {
    uint64_t prior = 0, current = 0, pair = 0, stable = 0;
    uint32_t frame = 0;
  };
  struct Fault {
    uint64_t revoked = 0;
    uint32_t frame = 0, batch_frame = 0, conflict = 0;
    bool grouped = false, cooling = false;
  };
  std::array<History, kBlocks> history_{};
  std::array<Fault, kBlocks> faults_{};
  uint32_t frame_ = 0;
  bool enabled_ = false;
};
}  // namespace xe::gpu

#endif  // XENIA_GPU_GEOMETRY_UPLOAD_H_
