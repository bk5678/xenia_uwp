#ifndef XENIA_GPU_VALIDATED_RANGE_CACHE_H_
#define XENIA_GPU_VALIDATED_RANGE_CACHE_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace xe::gpu {
// Positive results only. The caller must serialize every operation with the
// same lock protecting page validity. Invalidations use inclusive page bounds,
// including any expansion performed by the memory invalidation callback.
// Collisions simply evict an entry; they cannot produce a false cache hit.
class ValidatedRangeCache {
 public:
  bool Contains(uint32_t first, uint32_t last) const {
    return entries_[Slot(first, last)] == Key(first, last);
  }
  void Insert(uint32_t first, uint32_t last) {
    entries_[Slot(first, last)] = Key(first, last);
  }
  void Invalidate(uint32_t first, uint32_t last) {
    for (auto& key : entries_) {
      if (key && uint32_t((key >> 32) - 1) <= last &&
          uint32_t(key) >= first) {
        key = 0;
      }
    }
  }
  void Clear() { entries_.fill(0); }

 private:
  // SharedMemory has at most 2^29 pages even with one-byte pages, so first + 1
  // cannot overflow here; zero is reserved for an empty slot.
  static uint64_t Key(uint32_t first, uint32_t last) {
    return (uint64_t(first + 1) << 32) | last;
  }
  static size_t Slot(uint32_t first, uint32_t last) {
    return ((first * 2654435761u) ^ (last * 2246822519u)) & 15u;
  }
  std::array<uint64_t, 16> entries_{};
};
}  // namespace xe::gpu
#endif  // XENIA_GPU_VALIDATED_RANGE_CACHE_H_
