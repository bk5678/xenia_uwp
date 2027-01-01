/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_VERTEX_FETCH_SLOTS_H_
#define XENIA_GPU_VERTEX_FETCH_SLOTS_H_

#include <bit>
#include <cstdint>

#include "xenia/gpu/xenos.h"

namespace xe::gpu {

// Built once from the completed operand map, before publishing analysis.
// Only slot numbers are fixed. Never cache a fetch descriptor, its validity,
// memory ownership or a guest address here.
struct VertexFetchSlots {
  static constexpr uint32_t kLimit = 4;
  uint32_t count = 0;
  uint8_t slot[kLimit] = {};

  static VertexFetchSlots Build(const uint32_t (&bitmap)[3]) {
    VertexFetchSlots result;
    for (uint32_t bank = 0; bank < 3; ++bank) {
      for (uint32_t bits = bitmap[bank]; bits; bits &= bits - 1) {
        if (result.count == kLimit) return {};
        result.slot[result.count++] =
            uint8_t(bank * 32 + std::countr_zero(bits));
      }
    }
    return result;
  }

  // Zero and wide layouts use the ordinary path. On failure the caller
  // discards all outputs. Only read live slots and preserve ascending order.
  template <typename Registers>
  XE_FORCEINLINE bool Read(const Registers& regs, bool allow_invalid,
                           uint32_t* addresses, uint32_t* lengths) const {
    const uint32_t n = count;
    if (n - 1 >= kLimit) return false;
    const uint32_t allowed = uint32_t(allow_invalid) << 1;
    if (!ReadSlot<0>(regs, allowed, addresses, lengths)) return false;
    if (n == 1) return true;
    if (!ReadSlot<1>(regs, allowed, addresses, lengths)) return false;
    if (n == 2) return true;
    if (!ReadSlot<2>(regs, allowed, addresses, lengths)) return false;
    return n == 3 || ReadSlot<3>(regs, allowed, addresses, lengths);
  }

 private:
  template <uint32_t I, typename Registers>
  XE_FORCEINLINE bool ReadSlot(const Registers& regs, uint32_t allowed,
                               uint32_t* addresses, uint32_t* lengths) const {
    // Bit 0 identifies a buffer, bit 1 marks a valid descriptor.
    static_assert(uint32_t(xenos::FetchConstantType::kVertex) == 3 &&
                  uint32_t(xenos::FetchConstantType::kInvalidVertex) == 1);
    const uint32_t index = slot[I];
    if (index >= 96) return false;
    const auto value = regs.GetVertexFetch(index);
    if ((uint32_t(value.type) | allowed) != 3) return false;
    addresses[I] = value.address;
    lengths[I] = value.size;
    return true;
  }
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_VERTEX_FETCH_SLOTS_H_
