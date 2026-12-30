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
    if (!enabled_ || last < first || (last >> 6) >= kBlocks ||
        last - first >= 16) return;
    if ((first >> 4) != (last >> 4)) {
      Record(first, first | 15u);
      first = last & ~15u;
    }
    Record(first, last);
  }

 private:
  // A four-way ring can fill four sectors in the same 64-page word.
  // Demand in a different sector must not erase the other three histories.
  void Record(uint32_t first, uint32_t last) {
    History& h = history_[first >> 4];
    const uint16_t requested = SectorMask(first, last);
    if (h.frame == frame_) {
      if (!(requested & ~h.current)) return;
      // Only a second request extending the sector is a split.
      if (h.current) h.split = true;
      h.current |= requested;
      return;
    }
    if (frame_ - h.frame <= 4) {
      // Validate speculative *extra* pages against actual requests. A
      // partial draw, camera cut or alternating producer can otherwise
      // cause the same unused data to be uploaded on every appearance.
      // Stop guessing individual pages beyond a moving endpoint. Prove a
      // full stretch of repeated demand before speculating on them again.
      h.visits = uint8_t((h.visits + 1) & 15);
      const uint16_t unused = h.predicted & ~h.current;
      if (unused | h.hold | h.probation | h.delay | h.cooldown) {
        if (h.probation || h.hold) {
          h.probation &= h.current;
          if (!h.visits) {
            h.hold &= ~h.probation;
            h.probation = h.hold;
          }
        }
        if (unused) h.hold |= unused;
        if (unused && 2 * std::popcount(unused) > std::popcount(h.predicted)) {
          h.delay = uint8_t(std::min(128u, std::max(8u, 2u * h.delay)));
          h.cooldown = h.delay;
        } else if (h.cooldown) {
          if (!--h.cooldown) h.hold &= ~h.stable;
        } else if (h.predicted) {
          h.delay = uint8_t(h.delay / 2);
        }
      }
      // A producer may append a different number of vertices each frame.
      // Track split visits independently of changes to the tail. Bits in
      // stable below still require three real demands for each page.
      h.split_visits = uint8_t((h.split_visits << 1) | int(h.split));
      const bool same = h.current == h.prior;
      h.split_history = uint8_t((same ? h.split_history << 1 : 0) |
                                int(h.split));
      h.stable = h.pair & h.current;
      h.pair = h.prior & h.current;
      h.prior = h.current;
    } else {
      h = {};
    }
    h.split = false;
    h.predicted = 0;
    h.current = requested;
    h.frame = frame_;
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
    // Copies are bounded to a sector. A write to another sector cannot
    // invalidate any part of the batch, even when its length varied. Keep
    // the whole-word cooldown for actual overlap, including partial writes.
    if (f.grouped && f.batch_frame == frame_) {
      const uint32_t first_sector = (first & 63) >> 4;
      const uint32_t last_sector = (last & 63) >> 4;
      const uint8_t touched = uint8_t((0xFu << first_sector) &
                                      (0xFu >> (3 - last_sector)));
      if (f.grouped & touched) {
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
    const uint32_t a = request.first;
    const uint32_t b = request.last;
    if (!enabled_ || b < a || (a >> 4) != (b >> 4) ||
        (a >> 6) >= kBlocks) return request;
    const History& h = history_[a >> 4];
    // Only a proven split can extend a request this wide. A single
    // unsplit range needs no lookup in the fault history.
    if (b - a >= 8 && (h.split_visits & 7u) != 7u) return request;
    Fault& f = faults_[a >> 6];
    if (h.frame != frame_ || !h.prior || frame_ - f.frame > 4) return request;
    if (f.cooling) {
      if (frame_ - f.conflict < 12) return request;
      f.cooling = false;
    }
    // Rotating buffers often have a different tail in every frame. Use
    // only the previous actual geometry footprint, with a conservative
    // three-visit intersection after speculative pages go unused.
    const uint16_t eligible = uint16_t(~h.hold);
    const uint16_t demand = (h.cooldown ? h.stable : h.prior) & eligible;
    // A stable sector can have only two or three revoked pages left
    // after selective write invalidation, even if the geometry uses a
    // larger range overall. Group that short run only after three actual
    // split requests. Valid and GPU-owned neighbours still break the run.
    const bool split = !h.cooldown && (h.split_history & 7) == 7 &&
                       h.stable == h.prior;
    const uint64_t wanted = Mask(a, b);
    const uint64_t released = f.revoked & ~(valid | gpu_written);
    if ((released & wanted) != wanted) return request;
    const uint32_t shift = a & 48u;
    if (frame_ - f.frame <= 1 && b - a < 8 &&
        (split || std::popcount(demand) >= (h.cooldown ? 8 : 4))) {
      const uint64_t mask = (uint64_t(demand) << shift) & released;
      if ((mask & wanted) == wanted) {
        const auto span = Contiguous(request, mask);
        const uint32_t extra = a - span.first + span.last - b;
        if (extra >= (split ? 1u : (h.cooldown ? 2u : 3u))) return span;
      }
    }
    // Smaller split runs, rotating buffers and changing tails. Only combine
    // a neighbour when it was read on all three recent split visits and
    // revoked by the CPU. No bridging of gaps or already valid pages.
    if (h.cooldown || (h.split_visits & 7u) != 7u || !h.stable) return request;
    const uint64_t stable = (uint64_t(h.stable & eligible) << shift) & released;
    if (!(stable & wanted)) return request;
    return Contiguous(request, stable | wanted);
  }

  // Only the command thread commits a planned range. Never count demand
  // already seen in this frame as a successful prediction.
  void Commit(Span requested, Span installed) {
    History& h = history_[installed.first >> 4];
    h.predicted |= SectorMask(installed.first, installed.last) &
                   ~(SectorMask(requested.first, requested.last) | h.current);
    Fault& f = faults_[installed.first >> 6];
    if (f.batch_frame != frame_) {
      f.batch_frame = frame_;
      f.grouped = 0;
    }
    f.grouped |= uint8_t(1u << ((installed.first & 63) >> 4));
  }

 private:
  // The caller verifies that the mask contains both endpoints and all
  // required pages. Count from each end separately, including bit 63.
  static Span Contiguous(Span request, uint64_t mask) {
    const uint32_t a = request.first;
    const uint32_t b = request.last;
    const uint32_t before = std::countl_one(mask << (63 - (a & 63)));
    const uint32_t after = std::countr_one(mask >> (b & 63));
    return {a + 1 - before, b + after - 1};
  }
  static uint64_t Mask(uint32_t first, uint32_t last) {
    return (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  }
  static uint16_t SectorMask(uint32_t first, uint32_t last) {
    return uint16_t((0xFFFFu << (first & 15)) & (0xFFFFu >> (15 - (last & 15))));
  }
  struct History {
    uint32_t frame = 0;
    uint16_t current = 0, prior = 0, pair = 0, stable = 0;
    uint16_t predicted = 0, hold = 0, probation = 0;
    uint8_t cooldown = 0, delay = 0, split_history = 0;
    uint8_t split_visits = 0, visits = 0;
    bool split = false;
  };
  struct Fault {
    uint64_t revoked = 0;
    uint32_t frame = 0, batch_frame = 0, conflict = 0;
    uint8_t grouped = 0;
    bool cooling = false;
  };
  std::array<History, kBlocks * 4> history_{};
  std::array<Fault, kBlocks> faults_{};
  uint32_t frame_ = 0;
  bool enabled_ = false;
};
}  // namespace xe::gpu

#endif  // XENIA_GPU_GEOMETRY_UPLOAD_H_
