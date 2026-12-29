/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_REPEAT_DRAW_H_
#define XENIA_GPU_D3D12_REPEAT_DRAW_H_

#include <cstddef>
#include <cstdint>

namespace xe::gpu::d3d12 {

// A repeated target identity by itself is insufficient. A transfer or clear
// may have moved that resource out of render-target or depth-write state.
template <typename Target, size_t Slots, typename StateReady>
inline bool TargetsStillBound(bool valid, const Target* const (&bound)[Slots],
                              Target* const* next, StateReady ready) {
  if (!valid) return false;
  for (size_t i = 0; i < Slots; ++i) {
    if (bound[i] != next[i] || (next[i] && !ready(*next[i], i == 0))) {
      return false;
    }
  }
  return true;
}

// Changing an active scale must retain normal query segment handling.
inline bool NeedsQueryScale(bool active, uint32_t previous, uint32_t scale) {
  return active && previous != scale;
}

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_REPEAT_DRAW_H_
