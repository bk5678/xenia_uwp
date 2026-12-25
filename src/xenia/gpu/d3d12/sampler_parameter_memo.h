/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_SAMPLER_PARAMETER_MEMO_H_
#define XENIA_GPU_D3D12_SAMPLER_PARAMETER_MEMO_H_

#include <array>
#include <cstdint>

#include "xenia/gpu/xenos.h"

namespace xe::gpu::d3d12 {

// Each device has fixed filterable-format capabilities. Keep only the
// decoded sampler bits, never a resource, heap offset or descriptor handle.
// Texture contents, transitions and descriptor lifetimes stay on their
// regular paths. The inputs are compared exactly, including all six words
// of the current fetch, independently of register write notifications.
struct SamplerParameterMemo {
  struct Key {
    std::array<uint32_t, 6> words;
    xenos::TextureFilter mag;
    xenos::TextureFilter min;
    xenos::TextureFilter mip;
    xenos::AnisoFilter aniso;
    int32_t override_level;
    bool operator==(const Key&) const = default;
  };
  struct Slot {
    Key key{};
    uint32_t value = 0;
    bool valid = false;
  };
  std::array<Slot, 32> slots{};
  uint64_t hits = 0;
  uint64_t lookups = 0;

  template <typename Binding>
  static Key Capture(const xenos::xe_gpu_texture_fetch_t& fetch,
                     const Binding& binding, int32_t override_level) {
    return {{fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
             fetch.dword_4, fetch.dword_5},
            binding.mag_filter, binding.min_filter, binding.mip_filter,
            binding.aniso_filter, override_level};
  }

  bool Lookup(uint32_t index, const Key& key, uint32_t& value) {
    ++lookups;
    const Slot& slot = slots[index];
    if (!slot.valid || slot.key != key) return false;
    ++hits;
    value = slot.value;
    return true;
  }
  void Remember(uint32_t index, const Key& key, uint32_t value) {
    slots[index] = {key, value, true};
  }
};

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_SAMPLER_PARAMETER_MEMO_H_
