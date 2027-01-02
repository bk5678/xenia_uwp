// Released under the BSD license in LICENSE.
#ifndef XENIA_BASE_SCENE_CACHE_H_
#define XENIA_BASE_SCENE_CACHE_H_

#include <atomic>
#include <cstdint>

namespace xe::scene_cache {
// Bounded warmup hints for an existing, image-specific instruction cache.
// A hint never holds guest code, a host pointer or a compiled entry point.
constexpr uint32_t kMaxFunctions = 2048;
constexpr uint32_t kBudgetMs = 5000;
constexpr uint32_t kExtent = 64;
inline std::atomic<bool> playing{false};

inline bool Scene(uint64_t draws) {
  return draws >= 2048 && draws < 1000000;
}
inline bool InRange(uint32_t address, uint32_t low, uint32_t high) {
  return !(address & 3u) && address >= low && address < high &&
         high - address >= kExtent;
}
// The image cache is selected by the hash of the complete patched image.
// Check the current entry again to exclude changed launch-time hooks.
inline uint32_t Tag(const uint8_t* code, uint32_t offset) {
  uint32_t result = 2166136261u ^ offset;
  for (unsigned i = 0; i < kExtent; ++i) {
    result = (result ^ code[i]) * 16777619u;
  }
  return 0x08000000u | (result & 0x07ffffffu);
}
struct Budget {
  uint32_t selected = 0;
  bool Available(uint64_t ms) const {
    return selected < kMaxFunctions && ms < kBudgetMs;
  }
};
}  // namespace xe::scene_cache
#endif  // XENIA_BASE_SCENE_CACHE_H_
