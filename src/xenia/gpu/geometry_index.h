// Released under the BSD license in LICENSE.
#ifndef XENIA_GPU_GEOMETRY_INDEX_H_
#define XENIA_GPU_GEOMETRY_INDEX_H_

#include <cstdint>
#include <cstring>

#include "xenia/gpu/geometry_gaps.h"

namespace xe::gpu {

// Transient R16 index data is not a copy of shared GPU memory. Only the
// draw which binds this view (or a validated continuation) can use it.
// No shared residency bit is set. Another consumer will upload normally.
class GeometryIndex {
 public:
  static constexpr uint32_t kMaxPages = 4;
  static constexpr uint32_t kFramePages = 256;
  static constexpr uint32_t kPage = 4096;
  static constexpr uint32_t kSlots = GeometryGaps::kRanges;
  struct Stats {
    uint32_t candidates = 0, copies = 0, pages = 0, reused = 0;
    uint32_t limited = 0, unavailable = 0, retry = 0, draws = 0;
  } stats;
  void Begin(bool enable) {
    enabled_ = enable;
    available_ = kFramePages;
    gpu_ = 0;
  }
  bool enabled() const { return enabled_; }
  uint64_t stamp() const { return stamp_; }
  uint32_t start() const { return first_ * kPage; }
  uint32_t length() const { return pages_ * kPage; }
  uint64_t address() const { return gpu_; }

  // Reuse only within this submission, with the same vertex inputs and
  // an unchanged publication generation for all pages, including watches.
  bool Matches(const uint32_t* offsets, const uint32_t* sizes, uint32_t n,
               uint64_t submission, uint64_t stamp) const {
    if (!enabled_ || !gpu_ || stamp != stamp_ || (stamp & 1) ||
        submission != submission_ || n != count_ || !sizes[0]) return false;
    const uint32_t word = offsets[0] - first_ * 1024u;
    if (word >= pages_ * 1024u || sizes[0] > pages_ * 1024u - word) return false;
    for (uint32_t i = 1; i < n; ++i) {
      if (offsets[i] != offsets_[i] || sizes[i] != sizes_[i]) return false;
    }
    return true;
  }

  // Plan() has already checked every allocation, GPU ownership and CPU
  // permission, under the same physical lock. Require exactly one gap,
  // consisting of ALL index pages and nothing else, with no vertex alias.
  static bool Isolated(const GeometryGaps& gaps, const uint32_t* offsets,
                       const uint32_t* sizes, uint32_t n) {
    if (n < 2 || n > kSlots || gaps.count != 1 || !gaps.pages ||
        gaps.pages > kMaxPages || gaps.spans[0].second != gaps.pages) return false;
    const uint32_t first = gaps.spans[0].first;
    if (first > GeometryGaps::kPages - gaps.pages) return false;
    const uint32_t last = first + gaps.pages - 1;
    for (uint32_t i = 0; i < n; ++i) {
      constexpr uint32_t words = GeometryGaps::kPages * 1024;
      if (!sizes[i] || offsets[i] >= words || sizes[i] > words - offsets[i])
        return false;
      const uint32_t a = offsets[i] >> 10;
      const uint32_t b = (offsets[i] + sizes[i] - 1) >> 10;
      if (i ? (a <= last && b >= first) : (a != first || b != last))
        return false;
    }
    return true;
  }

  template <typename Reserve, typename ProtectAndRead>
  bool Stage(const GeometryGaps& gaps, const uint32_t* offsets,
             const uint32_t* sizes, uint32_t n, uint64_t submission,
             uint64_t stamp, Reserve reserve, ProtectAndRead protect) {
    if (!enabled_ || (stamp & 1) || !Isolated(gaps, offsets, sizes, n))
      return false;
    ++stats.candidates;
    const uint32_t first = gaps.spans[0].first;
    // Don't repeatedly copy one list when an unrelated write or a new
    // vertex binding invalidates the proof. Promote it to regular memory.
    if (gaps.pages > available_ ||
        (gpu_ && first < first_ + pages_ && first_ < first + gaps.pages)) {
      ++stats.limited;
      return false;
    }
    const uint32_t bytes = gaps.pages * kPage;
    uint64_t gpu = 0;
    auto* target = reserve(bytes, gpu);
    if (!target || !gpu || (gpu & 3)) {
      ++stats.unavailable;
      return false;
    }
    // The callback arms physical write watches BEFORE reading. Never read
    // a mapped GPU upload buffer. The pool owns the storage until the fence.
    auto* source = protect(first * kPage, bytes);
    if (!source) {
      ++stats.unavailable;
      return false;
    }
    std::memcpy(target, source, bytes);
    first_ = first;
    pages_ = gaps.pages;
    count_ = n;
    for (uint32_t i = 1; i < n; ++i) {
      offsets_[i] = offsets[i];
      sizes_[i] = sizes[i];
    }
    gpu_ = gpu;
    submission_ = submission;
    stamp_ = stamp;
    available_ -= pages_;
    ++stats.copies;
    stats.pages += pages_;
    return true;
  }

  bool Contains(uint32_t base, uint32_t count) const {
    const uint32_t relative = base - start();
    return enabled_ && gpu_ && !(base & 1) && count && relative < length() &&
           count <= (length() - relative) / 2;
  }

  // Explicit IA binds on both sides separate this draw from any open
  // indirect group. Restore even on a failed draw. The graphics pipeline
  // continues to own the original full shared R16 view.
  template <typename Bind, typename Issue>
  bool Draw(uint64_t shared, uint32_t capacity, uint32_t base, uint32_t count,
            Bind bind, Issue issue) {
    if (!Contains(base, count)) return false;
    bind(gpu_, length());
    const bool ok = issue(base - start());
    bind(shared, capacity);
    stats.draws += ok;
    return ok;
  }

 private:
  bool enabled_ = false;
  uint32_t available_ = 0;
  uint32_t first_ = 0, pages_ = 0, count_ = 0;
  uint32_t offsets_[kSlots]{}, sizes_[kSlots]{};
  uint64_t stamp_ = 0, submission_ = 0, gpu_ = 0;
};

}  // namespace xe::gpu
#endif  // XENIA_GPU_GEOMETRY_INDEX_H_
