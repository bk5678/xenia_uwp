/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_TRIANGLE_RASTER_H_
#define XENIA_GPU_D3D12_TRIANGLE_RASTER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "xenia/gpu/register_file.h"

namespace xe::gpu::d3d12 {

// The non-tessellated, 16-bit DMA list has neither a restart nor a conversion.
// Reject unusual endian modes and malformed counts so that the general
// primitive processor retains all error handling, clamps and diagnostics.
struct DirectTriangleIndex {
  uint32_t start;
  uint32_t count;
  xenos::Endian endian;

  static bool Try(const RegisterFile& regs, uint32_t capacity,
                  DirectTriangleIndex& out) {
    const auto vgt = regs.Get<reg::VGT_DRAW_INITIATOR>();
    if (vgt.prim_type != xenos::PrimitiveType::kTriangleList ||
        vgt.source_select != xenos::SourceSelect::kDMA ||
        vgt.index_size != xenos::IndexFormat::kInt16 || !vgt.num_indices ||
        (xenos::IsMajorModeExplicit(vgt.major_mode, vgt.prim_type) &&
         regs.Get<reg::VGT_OUTPUT_PATH_CNTL>().path_select ==
             xenos::VGTOutputPath::kTessellationEnable)) {
      return false;
    }
    const auto dma = regs.Get<reg::VGT_DMA_SIZE>();
    const uint32_t base = regs[XE_GPU_REG_VGT_DMA_BASE] & ~uint32_t(1);
    if (vgt.num_indices > dma.num_words ||
        (dma.swap_mode != xenos::Endian::kNone &&
         dma.swap_mode != xenos::Endian::k8in16) ||
        base > capacity || vgt.num_indices * 2u > capacity - base) {
      return false;
    }
    out = {base, vgt.num_indices, dma.swap_mode};
    return true;
  }
};

// Complements DrawPipelineInputs. Only compare after the previous PSO, both
// shaders, render target ownership and formats have matched. User clip planes,
// non-polygonal draws, ROV, tessellation and exports are excluded by the caller.
// Viewport, scissor, tessellation limits, blend and alpha state are exact bits.
// Index offset and limits are intentionally refreshed on each draw.
struct TriangleRasterInputs {
  // Internal snapshot order. Adjacent register words are compared in
  // contiguous groups without materializing a second snapshot.
  static constexpr uint32_t kRegisters[] = {
      XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL,
      XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR,
      XE_GPU_REG_PA_SC_WINDOW_OFFSET,
      XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL,
      XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR,
      XE_GPU_REG_RB_BLEND_RED,
      XE_GPU_REG_RB_BLEND_GREEN,
      XE_GPU_REG_RB_BLEND_BLUE,
      XE_GPU_REG_RB_BLEND_ALPHA,
      XE_GPU_REG_RB_ALPHA_REF,
      XE_GPU_REG_PA_CL_VPORT_XSCALE,
      XE_GPU_REG_PA_CL_VPORT_XOFFSET,
      XE_GPU_REG_PA_CL_VPORT_YSCALE,
      XE_GPU_REG_PA_CL_VPORT_YOFFSET,
      XE_GPU_REG_PA_CL_VPORT_ZSCALE,
      XE_GPU_REG_PA_CL_VPORT_ZOFFSET,
      XE_GPU_REG_PA_CL_VTE_CNTL,
      XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL,
      XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL,
      XE_GPU_REG_PA_SU_VTX_CNTL,
  };
  static constexpr size_t kCount = sizeof(kRegisters) / sizeof(kRegisters[0]);
  uint32_t scale_x;
  uint32_t scale_y;
  uint32_t used_textures;
  uint32_t targets;
  int32_t anisotropy;
  bool gamma_as_unorm;
  bool truncate_fixed;
  bool volume_as_2d;
  std::array<uint32_t, kCount> words;

  template <size_t... I>
  static std::array<uint32_t, kCount> Read(const RegisterFile& file,
                                          std::index_sequence<I...>) {
    return {file[kRegisters[I]]...};
  }
  static auto Capture(const RegisterFile& file) {
    return Read(file, std::make_index_sequence<kCount>{});
  }
  bool operator==(const TriangleRasterInputs&) const = default;
};

template <typename Constants>
inline bool UpdateTriangleIndices(const RegisterFile& regs, xenos::Endian endian,
                                  Constants& data) {
  const auto offset = regs.Get<reg::VGT_INDX_OFFSET>().indx_offset;
  const auto minimum = regs.Get<reg::VGT_MIN_VTX_INDX>().min_indx;
  const auto maximum = regs.Get<reg::VGT_MAX_VTX_INDX>().max_indx;
  const bool changed =
      data.vertex_index_endian != endian || data.vertex_index_offset != offset ||
      data.vertex_index_min != minimum || data.vertex_index_max != maximum;
  data.vertex_index_endian = endian;
  data.vertex_index_offset = offset;
  data.vertex_index_min = minimum;
  data.vertex_index_max = maximum;
  return changed;
}

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_TRIANGLE_RASTER_H_
