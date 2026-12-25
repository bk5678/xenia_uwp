/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_TRIANGLE_RUN_H_
#define XENIA_GPU_D3D12_TRIANGLE_RUN_H_

#include <bit>
#include <cstddef>
#include <cstdint>

#include "xenia/gpu/d3d12/draw_pipeline_inputs.h"
#include "xenia/gpu/d3d12/triangle_raster.h"

namespace xe::gpu::d3d12 {

// A wrapped nonempty successor is valid. Reject idle and uninitialized
// pointers, unaligned or out-of-range ring positions and large command lists.
inline bool CanJoinQueuedPrimary(uint32_t end_bytes, uint32_t ring_bytes,
                                 uint32_t next_words, size_t recorded,
                                 size_t capacity) {
  return !(end_bytes & 3) && end_bytes < ring_bytes && !(ring_bytes & 3) &&
         next_words != 0xBAADF00D && next_words < ring_bytes / 4 &&
         next_words != end_bytes / 4 && recorded && recorded <= capacity / 8;
}

// Continuation of a successful native, clipped, non-exporting draw. Re-read
// the actual registers even on platforms where not every write is observed.
// No hashing, no guest pointers and no assumption that DMA buffers are static.
inline bool MatchTriangleRegisters(const RegisterFile& regs,
                                   const DrawPipelineInputs& state,
                                   const TriangleRasterInputs& raster) {
  return !regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable &&
         !regs.Get<reg::PA_CL_CLIP_CNTL>().ucp_ena &&
         state.regs == DrawPipelineInputs::CaptureRegisters(
                           regs, std::make_index_sequence<
                                     DrawPipelineInputs::kCount>{}) &&
         raster.words == TriangleRasterInputs::Capture(regs);
}

struct TriangleRunRanges {
  static constexpr uint32_t kMax = 5;
  uint32_t addresses[kMax];
  uint32_t lengths[kMax];
  uint32_t count;

  bool Collect(const RegisterFile& regs, const uint32_t (&fetches)[3],
               const DirectTriangleIndex& index, bool allow_invalid) {
    // Include the enclosing words for a halfword-aligned 16-bit DMA list.
    // The D3D buffer is 4-byte aligned and page checks use whole pages.
    addresses[0] = index.start >> 2;
    lengths[0] = ((index.start & 3u) + index.count * 2u + 3u) >> 2;
    count = 1;
    for (uint32_t i = 0; i != 3; ++i) {
      uint32_t bits = fetches[i];
      while (bits) {
        if (count == kMax) return false;
        const auto fetch = regs.GetVertexFetch(
            i * 32 + static_cast<uint32_t>(std::countr_zero(bits)));
        bits &= bits - 1;
        if (fetch.type != xenos::FetchConstantType::kVertex &&
            (!allow_invalid ||
             fetch.type != xenos::FetchConstantType::kInvalidVertex)) {
          return false;
        }
        addresses[count] = fetch.address;
        lengths[count++] = fetch.size;
      }
    }
    return count > 1;
  }
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_TRIANGLE_RUN_H_
