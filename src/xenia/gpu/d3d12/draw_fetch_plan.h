/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_D3D12_DRAW_FETCH_PLAN_H_
#define XENIA_GPU_D3D12_DRAW_FETCH_PLAN_H_

#include <bit>
#include <cstdint>

#include "draw_constant_copy.h"

namespace xe::gpu::d3d12 {

// The DXBC fetch bank has 48 float4s. vfetch reads an absolute 8-byte
// slot, tfetch an absolute 24-byte slot. Mini fetches inherit the full
// fetch's slot. Use all parsed texture operands, including instructions
// that need no SRV. An SRV or sampler binding mask alone is insufficient.
class FetchUploadPlan {
 public:
  static constexpr uint32_t kAll = (1u << 12) - 1;
  static constexpr uint32_t kLast = 1u << 11;

  template <typename Bindings>
  uint32_t Lines(const uint32_t (&vertices)[3], const Bindings& textures) {
    if (lines_ != UINT32_MAX) return lines_;
    uint32_t result = 0;
    for (uint32_t bank = 0; bank != 3; ++bank) {
      for (uint32_t i = 0; i != 4; ++i) {
        if (vertices[bank] & (255u << (8 * i))) {
          result |= 1u << (4 * bank + i);
        }
      }
    }
    for (const auto& binding : textures) {
      if (binding.fetch_constant >= 32) return lines_ = kAll;
      const uint32_t start = 24 * binding.fetch_constant;
      result |= (1u << (start >> 6)) | (1u << ((start + 23) >> 6));
    }
    lines_ = result;
    return lines_;
  }

  template <typename Shader>
  static uint32_t Required(const Shader* vs, const Shader* ps) {
    if (!vs) return kAll;
    const uint32_t lines =
        vs->FetchConstantLines() | (ps ? ps->FetchConstantLines() : 0u);
    return lines && !(lines & ~kAll) ? lines : kAll;
  }

  // Always reserve the full bank at the original address and offsets.
  // The mask describes this allocation alone. Never borrow any part of
  // a previous allocation, or read from write-combined memory.
  static void Copy(uint8_t* out, const void* source, uint32_t mask) {
    const auto* in = static_cast<const uint8_t*>(source);
    if (mask == kAll || !mask || (mask & ~kAll)) {
      CopyDrawConstants<768>(out, in);
      return;
    }
    auto line = [out, in](uint32_t i) {
      CopyDrawConstants<64>(out + 64 * i, in + 64 * i);
    };
    // Most shaders read a prefix of the texture slots and the highest
    // vertex slots. Coalesce adjacent stores without touching padding.
    const uint32_t low = mask & ~kLast;
    if (!(low & (low + 1))) {
      for (uint32_t i = 0, bits = low; bits; ++i, bits >>= 1) line(i);
      if (mask & kLast) line(11);
      return;
    }
    while (mask) {
      line(static_cast<uint32_t>(std::countr_zero(mask)));
      mask &= mask - 1;
    }
  }

 private:
  uint32_t lines_ = UINT32_MAX;
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_DRAW_FETCH_PLAN_H_
