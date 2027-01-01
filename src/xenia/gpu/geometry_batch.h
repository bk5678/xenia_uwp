/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_GEOMETRY_BATCH_H_
#define XENIA_GPU_GEOMETRY_BATCH_H_

#include <algorithm>
#include <cstdint>

#include "xenia/gpu/geometry_gaps.h"
#include "xenia/gpu/geometry_upload.h"

namespace xe::gpu {

// Streaming and capture gates are evaluated once at frame start. Lock reuse
// protects a CPU snapshot. It does not require timing two memcpy variants.
struct GeometryPolicy {
  bool compare;
  bool reuse;
  bool resume;
  static constexpr GeometryPolicy Resolve(bool streaming, bool safe,
                                          bool resume_draws, bool compare_copy) {
    const bool compare = streaming && safe && compare_copy;
    const bool resume = streaming && safe && resume_draws;
    return {compare, compare || resume, resume};
  }
};

// Keep the exact demand even if we cannot add a prediction. The caller holds
// the physical lock while validating, recording the copies and rearming
// watches. Each proposed extra page must have been demanded before, revoked
// by the CPU, still invalid, resident, CPU-owned and readable now.
struct GeometryBatch {
  using Span = GeometryUpload::Span;
  struct Extension {
    Span requested;
    Span installed;
  };
  Extension extensions[GeometryGaps::kRanges];
  uint32_t groups = 0, extra = 0, refused = 0, joined = 0;

  template <typename Valid, typename GpuWritten, typename Permit>
  void Expand(GeometryGaps& gaps, GeometryUpload& history, Valid valid,
              GpuWritten gpu_written, Permit permit) {
    groups = extra = refused = joined = 0;
    if (!gaps.count || !history.enabled() || gaps.pages >= GeometryGaps::kLimit)
      return;
    uint32_t out = 0;
    for (uint32_t i = 0; i < gaps.count; ++i) {
      const auto [start, length] = gaps.spans[i];
      const Span request{start, start + length - 1};
      const uint32_t block = start >> 6;
      Span span = history.Plan(request, valid(block), gpu_written(block));
      // Never claim pages belonging to a second request as speculation.
      // A prior extension may reach right up to this gap, but not into it.
      const uint32_t end =
          out ? gaps.spans[out - 1].first + gaps.spans[out - 1].second : 0;
      span.first = std::max(span.first, end);
      if (i + 1 < gaps.count) {
        span.last = std::min(span.last, gaps.spans[i + 1].first - 1);
      }
      const uint32_t added = span.last + 1 - span.first - length;
      if (added) {
        if (added <= GeometryGaps::kLimit - gaps.pages &&
            permit(span.first, span.last)) {
          extensions[groups++] = {request, span};
          gaps.pages += added;
          extra += added;
        } else {
          ++refused;
          span = request;
        }
      }
      if (out && span.first == end) {
        gaps.spans[out - 1].second += span.last + 1 - span.first;
        ++joined;
      } else {
        gaps.spans[out++] = {span.first, span.last + 1 - span.first};
      }
    }
    gaps.count = out;
  }

  void Commit(GeometryUpload& history) const {
    for (uint32_t i = 0; i < groups; ++i) {
      history.Commit(extensions[i].requested, extensions[i].installed);
    }
  }
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_GEOMETRY_BATCH_H_
