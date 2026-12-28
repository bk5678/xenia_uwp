/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_PPC_PPC_WORD_ROTATE_H_
#define XENIA_CPU_PPC_PPC_WORD_ROTATE_H_

#include <cstdint>

namespace xe::cpu::ppc {

// Select only for masks with no upper-half bits and 0 <= shift < 32.
// Bits [shift, 32) come from the left shift. Bits [0, shift) come from
// the right shift. Neither selection can leak upper guest register bits.
struct WordRotate {
  enum class Kind { kMask, kLeft, kRight, kRotate };

  static constexpr Kind Select(uint32_t shift, uint32_t mask) {
    if (!shift) return Kind::kMask;
    const uint32_t high = UINT32_MAX << shift;
    if (!(mask & ~high)) return Kind::kLeft;
    if (!(mask & high)) return Kind::kRight;
    return Kind::kRotate;
  }

  static constexpr uint32_t LeftMask(uint32_t shift, uint32_t mask) {
    // The low bits are already zero. Keep the existing cheap zero-extend
    // for the common shift-only case.
    return mask | ((uint32_t(1) << shift) - 1);
  }
};

}  // namespace xe::cpu::ppc

#endif  // XENIA_CPU_PPC_PPC_WORD_ROTATE_H_
