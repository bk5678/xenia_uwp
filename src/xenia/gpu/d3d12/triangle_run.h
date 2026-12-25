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

// Avoid repeatedly probing an expensive continuation when a burst of
// dissimilar draws or nonresident buffers is in progress. The ordinary
// path is always legal. Retry after a bounded number of eligible draws.
struct TriangleRunBudget {
  uint32_t remaining = 64;
  uint32_t hits = 0;
  uint32_t cooldown = 0;

  bool Probe() {
    if (cooldown) {
      --cooldown;
      return false;
    }
    if (!remaining) {
      remaining = 64;
      const bool sparse = hits < 32;
      hits = 0;
      if (sparse) {
        cooldown = 383;
        return false;
      }
    }
    --remaining;
    return true;
  }
};

// Mirrors the reference packing in full setup. A texture rebind
// does not change the viewport, clipping, scaling or depth. Re-read all
// active signs, integer scales and resolution flags after the normal load.
template <typename Cache, typename Constants>
inline bool UpdateTextureConstants(Cache& cache, uint32_t mask, Constants& data) {
  uint32_t changed = 0;
  uint32_t scaled = 0;
  while (mask) {
    const uint32_t i = static_cast<uint32_t>(std::countr_zero(mask));
    mask &= mask - 1;
    const uint32_t shift = (i & 3) * 8;
    uint32_t& signs = data.texture_swizzled_signs[i >> 2];
    uint32_t packed = (signs & ~(uint32_t(255) << shift)) |
                      (uint32_t(cache.GetActiveTextureSwizzledSigns(i)) << shift);
    changed |= signs ^ packed;
    signs = packed;
    uint32_t scale = cache.GetActiveIntegerScaleBits(i);
    changed |= data.texture_integer_scale_bits[i] ^ scale;
    data.texture_integer_scale_bits[i] = scale;
    scaled |= uint32_t(cache.IsActiveTextureResolutionScaled(i)) << i;
  }
  changed |= data.textures_resolution_scaled ^ scaled;
  data.textures_resolution_scaled = scaled;
  return changed != 0;
}

// Continuation of a successful native, non-exporting draw. Re-read
// the actual registers even on platforms where not every write is observed.
// No hashing, no guest pointers and no assumption that DMA buffers are static.
inline bool MatchTriangleRegisters(const RegisterFile& regs,
                                   const DrawPipelineInputs& state,
                                   const TriangleRasterInputs& raster,
                                   bool allow_scissor = false) {
  // The target cache separately confirms the exact scissor height.
  return (allow_scissor || !regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable) &&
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
