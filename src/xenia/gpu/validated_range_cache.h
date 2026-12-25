#ifndef XENIA_GPU_VALIDATED_RANGE_CACHE_H_
#define XENIA_GPU_VALIDATED_RANGE_CACHE_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace xe::gpu {
// Positive results only. All writers hold the page-validity lock. The GPU
// thread may test a single published key outside the lock. Invalidate before
// dropping validity, never after. Invalidations use inclusive page bounds,
// including any expansion performed by the memory invalidation callback.
// Collisions simply evict an entry; they cannot produce a false cache hit.
class ValidatedRangeCache {
 public:
  bool Contains(uint32_t first, uint32_t last) const {
    return entries_[Slot(first, last)].load(std::memory_order_acquire) ==
           Key(first, last);
  }
  void Insert(uint32_t first, uint32_t last) {
    entries_[Slot(first, last)].store(Key(first, last),
                                      std::memory_order_release);
  }
  void Invalidate(uint32_t first, uint32_t last) {
    for (auto& slot : entries_) {
      const auto key = slot.load(std::memory_order_relaxed);
      if (key && uint32_t((key >> 32) - 1) <= last &&
          uint32_t(key) >= first) {
        slot.store(0, std::memory_order_release);
      }
    }
  }
  void Clear() {
    for (auto& slot : entries_) slot.store(0, std::memory_order_release);
  }

 private:
  // SharedMemory has at most 2^29 pages even with one-byte pages, so first + 1
  // cannot overflow here; zero is reserved for an empty slot.
  static uint64_t Key(uint32_t first, uint32_t last) {
    return (uint64_t(first + 1) << 32) | last;
  }
  static size_t Slot(uint32_t first, uint32_t last) {
    // Use high bits: aligned and single-page buffers otherwise collide.
    return ((first * 2654435761u) ^ (last * 2246822519u)) >> 28;
  }
  std::array<std::atomic<uint64_t>, 16> entries_{};
};
}  // namespace xe::gpu
#endif  // XENIA_GPU_VALIDATED_RANGE_CACHE_H_
