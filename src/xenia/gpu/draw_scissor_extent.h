/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_DRAW_SCISSOR_EXTENT_H_
#define XENIA_GPU_DRAW_SCISSOR_EXTENT_H_

#include <algorithm>
#include <cstdint>

#include "xenia/gpu/register_file.h"

namespace xe::gpu {

// The unclipped branch of DrawExtentEstimator::EstimateMaxY consults
// vertices for unrestricted 8192 x 8192 scissors, or when explicitly
// requested. Only accept a smaller scissor whose exact, signed bottom
// matches the previous ownership decision. A render-target clamp, a
// policy change or a previous vertex-dependent estimate cannot expand it.
inline bool SameScissorExtent(const RegisterFile& regs, uint32_t last_height,
                              bool estimate_with_scissor) {
  if (estimate_with_scissor) return false;
  const auto window = regs.Get<reg::PA_SC_WINDOW_SCISSOR_BR>();
  const auto screen = regs.Get<reg::PA_SC_SCREEN_SCISSOR_BR>();
  int32_t right = int32_t(window.br_x);
  int32_t bottom = int32_t(window.br_y);
  if (!regs.Get<reg::PA_SC_WINDOW_SCISSOR_TL>().window_offset_disable) {
    const auto offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
    right += offset.window_x_offset;
    bottom += offset.window_y_offset;
  }
  right = std::min(right, int32_t(screen.br_x));
  bottom = std::min(bottom, int32_t(screen.br_y));
  constexpr int32_t limit = int32_t(xenos::kTexture2DCubeMaxWidthHeight);
  return (right < limit || bottom < limit) &&
         uint32_t(std::max(bottom, int32_t(0))) == last_height;
}

}  // namespace xe::gpu

#endif  // XENIA_GPU_DRAW_SCISSOR_EXTENT_H_
