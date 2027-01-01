/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_D3D12_REGISTER_PATCH_H_
#define XENIA_GPU_D3D12_REGISTER_PATCH_H_

#include <bit>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#include <immintrin.h>
#endif

namespace xe::gpu::d3d12 {

// For complete, disjoint, side-effect-free constant packets only. Compare
// exact register bits, even for NaNs, subnormals and signed zero. Retain the
// enclosing changed range so no caller can miss an intervening dirty word.
struct RegisterPatch {
  static constexpr uint32_t kMaximum = 32;
  uint32_t first;
  uint32_t count;

  static RegisterPatch Apply(uint32_t* bank, const void* payload,
                             uint32_t words) {
    if (!words || words > kMaximum) return {0, 0};
    const auto* bytes = static_cast<const uint8_t*>(payload);
    uint32_t changed = 0;
    uint32_t i = 0;
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
    const auto flip = _mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (; i + 4 <= words; i += 4) {
      const auto a = _mm_shuffle_epi8(_mm_loadu_si128(
          reinterpret_cast<const __m128i*>(bytes + 4 * i)), flip);
      auto* out = reinterpret_cast<__m128i*>(bank + i);
      const auto equal = _mm_cmpeq_epi32(_mm_loadu_si128(out), a);
      const auto mask = uint32_t(_mm_movemask_ps(_mm_castsi128_ps(equal))) ^ 15;
      if (mask) {
        _mm_storeu_si128(out, a);
        changed |= mask << i;
      }
    }
#endif
    for (; i < words; ++i) {
      uint32_t word;
      std::memcpy(&word, bytes + 4 * i, sizeof(word));
      const uint32_t value = (word >> 24) | ((word >> 8) & 0xFF00u) |
                             ((word << 8) & 0xFF0000u) | (word << 24);
      if (bank[i] != value) {
        bank[i] = value;
        changed |= 1u << i;
      }
    }
    if (!changed) return {0, 0};
    const auto low = uint32_t(std::countr_zero(changed));
    return {low, uint32_t(std::bit_width(changed)) - low};
  }
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_REGISTER_PATCH_H_
