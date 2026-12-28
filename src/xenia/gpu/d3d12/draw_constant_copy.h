/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_D3D12_DRAW_CONSTANT_COPY_H_
#define XENIA_GPU_D3D12_DRAW_CONSTANT_COPY_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#include <emmintrin.h>
#endif

namespace xe::gpu::d3d12 {

// A write-only D3D12 upload slice and a disjoint register bank. The fetch
// bank occupies 48 vectors, the bool / loop bank 10. Read exactly the
// corresponding range even if the source is at a page boundary. Ordinary
// stores retain the existing upload pool's publication and fence rules.
template <size_t Bytes>
inline void CopyDrawConstants(void* destination, const void* source) {
  static_assert(Bytes == 768 || Bytes == 160 || Bytes == 64);
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  auto* out = static_cast<uint8_t*>(destination);
  auto* in = static_cast<const uint8_t*>(source);
  auto copy_vector = [out, in](size_t at) {
    const __m128i value =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + at));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + at), value);
  };
  constexpr size_t lines_end = Bytes & ~size_t(63);
  for (size_t i = 0; i < lines_end; i += 64) {
    copy_vector(i);
    copy_vector(i + 16);
    copy_vector(i + 32);
    copy_vector(i + 48);
  }
  if constexpr (Bytes != lines_end) {
    static_assert(Bytes - lines_end == 32);
    copy_vector(lines_end);
    copy_vector(lines_end + 16);
  }
#else
  std::memcpy(destination, source, Bytes);
#endif
}

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_DRAW_CONSTANT_COPY_H_
