/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_DRAW_PIPELINE_INPUTS_H_
#define XENIA_GPU_D3D12_DRAW_PIPELINE_INPUTS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "xenia/gpu/register_file.h"

namespace xe::gpu::d3d12 {

// For ordinary, non-restart, non-tessellated triangle lists only. The host
// target cache checks draw extent, owner, format, pitch, scale and sample
// count independently. This captures the remaining inputs to the shader
// modifications and PipelineCache::GetCurrentStateDescription. Compare the
// actual words, without relying on register writes going through one API.
// Index base/count, viewport, texture data and constants remain dynamic.
struct DrawPipelineInputs {
  // Internal snapshot order. Adjacent register words are compared in
  // contiguous groups without materializing a second snapshot.
  static constexpr uint32_t kRegisters[] = {
      XE_GPU_REG_RB_SURFACE_INFO,
      XE_GPU_REG_RB_COLOR_INFO,
      XE_GPU_REG_RB_DEPTH_INFO,
      XE_GPU_REG_RB_COLOR1_INFO,
      XE_GPU_REG_RB_COLOR2_INFO,
      XE_GPU_REG_RB_COLOR3_INFO,
      XE_GPU_REG_RB_COLOR_MASK,
      XE_GPU_REG_RB_STENCILREFMASK_BF,
      XE_GPU_REG_RB_STENCILREFMASK,
      XE_GPU_REG_SQ_PROGRAM_CNTL,
      XE_GPU_REG_SQ_CONTEXT_MISC,
      XE_GPU_REG_SQ_INTERPOLATOR_CNTL,
      XE_GPU_REG_RB_DEPTHCONTROL,
      XE_GPU_REG_RB_BLENDCONTROL0,
      XE_GPU_REG_RB_COLORCONTROL,
      XE_GPU_REG_PA_CL_CLIP_CNTL,
      XE_GPU_REG_PA_SU_SC_MODE_CNTL,
      XE_GPU_REG_RB_MODECONTROL,
      XE_GPU_REG_RB_BLENDCONTROL1,
      XE_GPU_REG_RB_BLENDCONTROL2,
      XE_GPU_REG_RB_BLENDCONTROL3,
      XE_GPU_REG_VGT_OUTPUT_PATH_CNTL,
      XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE,
      XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET,
      XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_SCALE,
      XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_OFFSET,
  };
  static constexpr size_t kCount = sizeof(kRegisters) / sizeof(kRegisters[0]);
  const void* vertex;
  const void* pixel;
  uint32_t depth;
  uint32_t mask;
  uint32_t flags;
  std::array<uint32_t, kCount> regs;

  template <size_t... I>
  static std::array<uint32_t, kCount> CaptureRegisters(
      const RegisterFile& file, std::index_sequence<I...>) {
    return {file[kRegisters[I]]...};
  }
  static DrawPipelineInputs Capture(const RegisterFile& file, const void* vs,
                                    const void* ps, uint32_t depth,
                                    uint32_t mask, bool apply_offset,
                                    bool clamp, bool depth24_in_shader,
                                    bool round_depth) {
    return {vs, ps, depth, mask,
            uint32_t(apply_offset) | (uint32_t(clamp) << 1) |
                (uint32_t(depth24_in_shader) << 2) |
                (uint32_t(round_depth) << 3),
            CaptureRegisters(file, std::make_index_sequence<kCount>{})};
  }
  bool operator==(const DrawPipelineInputs&) const = default;
};

// Valid only within one active submission. Consume the previous candidate
// before updating targets so a failed draw can't leave a stale result.
struct DrawPipelineMemo {
  DrawPipelineInputs inputs{};
  void* ready = nullptr;
  uint32_t bound_targets = 0;

  void Reset() { ready = nullptr; }
  bool Take(void* current, const DrawPipelineInputs& next, bool same_targets) {
    void* previous = std::exchange(ready, nullptr);
    return previous && current == previous && same_targets && inputs == next;
  }
  void Remember(const DrawPipelineInputs& next, void* pipeline,
                uint32_t targets) {
    inputs = next;
    ready = pipeline;
    bound_targets = targets;
  }
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_DRAW_PIPELINE_INPUTS_H_
