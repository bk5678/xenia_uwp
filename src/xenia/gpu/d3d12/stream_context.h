/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_D3D12_STREAM_CONTEXT_H_
#define XENIA_GPU_D3D12_STREAM_CONTEXT_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace xe::gpu::d3d12 {

// A proof lasts only inside one synchronous Consume call. It starts empty.
// Only an actual, validated triangle continuation can establish it, never
// a preceding generic draw, an unsuccessful probe or a skipped packet.
// Covers exactly the fixed context comparisons in MatchTriangleRegisters.
// The live DMA index, shaders, textures, root and memory still get checked.
template <typename Pipeline, typename Raster>
class StreamContext {
 public:
  static constexpr uint32_t kStart = 0x2000;
  static constexpr uint32_t kWords = 0x800;
  static constexpr auto Watch() {
    std::array<uint64_t, kWords / 64> result{};
    auto set = [&result](uint32_t word) {
      const uint32_t i = word - kStart;
      // An input outside the observed context file is a compile error.
      result[i >> 6] |= uint64_t(1) << (i & 63);
    };
    for (uint32_t word : Pipeline::kRegisters) set(word);
    for (uint32_t word : Raster::kRegisters) set(word);
    return result;
  }
  static constexpr bool Relevant(uint32_t first, uint32_t count) {
    uint32_t i = first - kStart;
    if (!count || i >= kWords || count > kWords - i) return true;
    // Context writes normally cover one or two words. Recheck on any
    // larger write crossing a word of the watch bitmap.
    const uint32_t bits = i & 63;
    if (count > 64 - bits) return true;
    return ((watched_[i >> 6] >> bits) & (~uint64_t(0) >> (64 - count))) != 0;
  }
  bool Watching(uint32_t first, uint32_t count) const {
    return valid_ && Relevant(first, count);
  }
  void Write(uint32_t first, uint32_t count) {
    if (valid_ && Relevant(first, count)) valid_ = false;
  }
  void Forget() { valid_ = false; }
  bool Take() {
    const bool result = valid_;
    valid_ = false;
    return result;
  }
  void Establish() { valid_ = true; }

 private:
  static constexpr auto watched_ = Watch();
  bool valid_ = false;
};

// An allocation remains valid only for untouched 64-byte lines. A later
// shader may use a previously irrelevant line, so remove it from coverage
// even if it isn't required by the current shader. Never change the
// descriptor-cache invalidation policy. Never read an upload heap.
struct FetchCoverage {
  static constexpr uint32_t kWords = 192;
  static constexpr uint32_t kAll = (1u << 12) - 1;
  static constexpr uint32_t AfterWrite(uint32_t lines, uint32_t word,
                                       uint32_t count) {
    if (!count || word >= kWords || count > kWords - word) return 0;
    const uint32_t first = word >> 4;
    const uint32_t end = (word + count + 15) >> 4;
    return lines & ~((1u << end) - (1u << first));
  }
};

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_STREAM_CONTEXT_H_
