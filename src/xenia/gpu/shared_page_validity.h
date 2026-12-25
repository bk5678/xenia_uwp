/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_SHARED_PAGE_VALIDITY_H_
#define XENIA_GPU_SHARED_PAGE_VALIDITY_H_

#include <atomic>
#include <cstdint>

namespace xe::gpu {

// A 64-page group has a single authoritative validity word. Writers are
// serialized by the global critical region. Use atomic references for every
// live access to that table, including the locked fallback. No separate
// validity copy and no partial multiword snapshots.
struct SharedPageValidity {
  using Word = std::atomic_ref<uint64_t>;
  static_assert(Word::required_alignment <= alignof(uint64_t));

  static uint64_t Load(uint64_t& block) {
    return Word(block).load(std::memory_order_acquire);
  }
  static void StoreLocked(uint64_t& block, uint64_t value) {
    Word(block).store(value, std::memory_order_release);
  }
  static bool Covers(uint64_t* blocks, uint32_t first, uint32_t last) {
    if (first > last || (first >> 6) != (last >> 6)) return false;
    const uint64_t mask =
        (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
    return (Load(blocks[first >> 6]) & mask) == mask;
  }
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_SHARED_PAGE_VALIDITY_H_
