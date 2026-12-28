/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_PM4_REGISTER_RUN_H_
#define XENIA_GPU_PM4_REGISTER_RUN_H_

#include <cstdint>
#include <cstring>

#include "xenia/base/byte_order.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/xenos.h"

namespace xe::gpu {

// Recheck sparsely populated command streams every eighth frame. Count
// writes, groups and direct draws using the existing reporting totals.
struct RegisterRunBudget {
  void EndFrame(bool active, uint64_t groups, uint64_t writes,
                uint64_t draws) {
    if (cooldown) {
      --cooldown;
    } else if (active) {
      const uint64_t count = writes - last_writes;
      if (count < 64 || count < 2 * (groups - last_groups) ||
          count < 2 * (draws - last_draws)) {
        cooldown = 7;
      }
    }
    last_groups = groups;
    last_writes = writes;
    last_draws = draws;
  }

  void ResetCounters() { last_groups = last_writes = last_draws = 0; }
  bool Allow() const { return cooldown == 0; }

 private:
  uint32_t cooldown = 0;
  uint64_t last_groups = 0;
  uint64_t last_writes = 0;
  uint64_t last_draws = 0;
};

// Consume only complete register writes in a contiguous part of the ring.
// Leave draws, predicates, memory reads, special registers and the packet
// at the physical wrap to the regular interpreter. No read-ahead past a
// packet until its writes (including invalidations) have completed.
struct RegisterRun {
  static_assert(XE_GPU_REG_DC_LUT_30_COLOR < 0x2000);
  static_assert(XE_GPU_REG_SHADER_CONSTANT_000_X == 0x4000);
  static_assert(XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 == 0x4800);
  static_assert(XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 == 0x48BF);
  static_assert(XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 == 0x4900);
  static_assert(XE_GPU_REG_SHADER_CONSTANT_LOOP_31 == 0x4927);

  uint32_t bytes = 0;
  uint32_t packets = 0;

  static uint32_t Read(const uint8_t* ptr) {
    uint32_t word;
    std::memcpy(&word, ptr, sizeof(word));
    return xe::byte_swap(word);
  }

  static bool Supported(uint32_t first, uint32_t words) {
    // Normal context registers, ALU constants, fetches, bools and loops.
    // Don't coalesce a write that crosses one of those register banks.
    if (!words || words > 0x800 || first > 0x4927) return false;
    const uint32_t end = first + words;
    return (first >= 0x2000 && end <= 0x2800) ||
           (first >= 0x4000 && end <= 0x4800) ||
           (first >= 0x4800 && end <= 0x48C0) ||
           (first >= 0x4900 && end <= 0x4928);
  }

  static bool Candidate(uint32_t packet) {
    if ((packet & 0xC0008000u) == 0) return (packet & 0x7FFFu) >= 0x2000;
    if ((packet & 0xC0000001u) != 0xC0000000u) return false;
    const uint32_t opcode = (packet >> 8) & 0x7Fu;
    return opcode == xenos::PM4_SET_CONSTANT ||
           opcode == xenos::PM4_SET_CONSTANT2 ||
           opcode == xenos::PM4_SET_SHADER_CONSTANTS;
  }

  // Caller has validated all count payload words are contiguous.
  static bool Decode(uint32_t packet, uint8_t* ptr, uint32_t count,
                     uint32_t& first, uint32_t& words, uint8_t*& payload) {
    words = count;
    payload = ptr + 4;
    if (!(packet & 0xC0008000u)) {
      first = packet & 0x7FFFu;
    } else {
      if ((packet & 0xC0000001u) != 0xC0000000u || count < 2) return false;
      const uint32_t opcode = (packet >> 8) & 0x7Fu;
      if (opcode == xenos::PM4_SET_CONSTANT) {
        const uint32_t offset_type = Read(payload);
        const uint32_t type = (offset_type >> 16) & 0xFF;
        constexpr uint32_t bases[] = {0x4000, 0x4800, 0x4900, 0x4908,
                                      0x2000};
        if (type >= 5) return false;
        first = bases[type] + (offset_type & 0x7FF);
        // The typed handlers assume that the start is in its bank.
        if (type == 1 && first >= 0x48C0) return false;
        if ((type == 2 || type == 3) && first >= 0x4928) return false;
      } else if (opcode == xenos::PM4_SET_CONSTANT2 ||
                 opcode == xenos::PM4_SET_SHADER_CONSTANTS) {
        first = Read(payload) & 0xFFFF;
      } else {
        return false;
      }
      --words;
      payload += 4;
    }
    if (!Supported(first, words)) return false;
    return true;
  }

  template <typename Write>
  static RegisterRun Consume(uint32_t packet, uint8_t* begin, uint32_t available,
                             Write write) {
    RegisterRun result;
    if (reinterpret_cast<uintptr_t>(begin) & 3) return result;
    while (available >= 8 && result.packets < 128) {
      uint8_t* ptr = begin + result.bytes;
      const uint32_t count = ((packet >> 16) & 0x3FFF) + 1;
      const uint32_t bytes = (count + 1) * 4;
      if (bytes > available) break;
      uint32_t first, words;
      uint8_t* payload;
      if (!Decode(packet, ptr, count, first, words, payload)) break;
      write(first, reinterpret_cast<uint32_t*>(payload), words);
      ++result.packets;
      result.bytes += bytes;
      available -= bytes;
      if (available < 8 || result.packets == 128) break;
      packet = Read(begin + result.bytes);
    }
    return result;
  }
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_PM4_REGISTER_RUN_H_
