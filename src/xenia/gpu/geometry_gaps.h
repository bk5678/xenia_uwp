/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_GEOMETRY_GAPS_H_
#define XENIA_GPU_GEOMETRY_GAPS_H_

#include <algorithm>
#include <bit>
#include <cstdint>
#include <utility>

namespace xe::gpu {

// Index and vertex fetches may touch the same page, in any order. Build an
// exact union of gaps under the physical memory lock. Never bridge a valid
// page, a sparse hole or an unrequested page. These are system pages of 4 KiB.
struct GeometryGaps {
  static constexpr uint32_t kPages = 1u << 17;
  static constexpr uint32_t kLimit = 16;
  static constexpr uint32_t kRanges = 5;
  using Span = std::pair<uint32_t, uint32_t>;
  Span spans[kRanges];
  uint32_t count = 0, pages = 0;

  // Failed collection is only a refusal. No allocation, upload, watch or
  // register change occurs here. Check all the dirty pages before committing.
  template <typename Allocated, typename Valid, typename Readable>
  bool Plan(const uint32_t* offsets, const uint32_t* lengths, uint32_t n,
            Allocated allocated, Valid valid, Readable readable) {
    count = pages = 0;
    if (n < 2 || n > kRanges) return false;
    Span inputs[kRanges];
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t start = offsets[i], size = lengths[i];
      if (!size || start >= kPages * 1024 ||
          size > kPages * 1024 - start) return false;
      uint32_t first = start >> 10;
      uint32_t last = (start + size - 1) >> 10;
      if (last - first >= 2048 || !allocated(first, last)) return false;
      uint32_t j = i;
      while (j && inputs[j - 1].first > first) {
        inputs[j] = inputs[j - 1];
        --j;
      }
      inputs[j] = {first, last};
    }
    uint32_t cursor = 0;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t a = std::max(cursor, inputs[i].first), b = inputs[i].second;
      if (a > b) continue;
      cursor = b + 1;
      for (uint32_t block = a >> 6; block <= b >> 6; ++block) {
        uint64_t need = ~uint64_t(valid(block));
        if (block == (a >> 6)) need &= UINT64_MAX << (a & 63);
        if (block == (b >> 6)) need &= UINT64_MAX >> (63 - (b & 63));
        while (need) {
          uint32_t bit = uint32_t(std::countr_zero(need));
          uint32_t len = uint32_t(std::countr_one(need >> bit));
          if (len > kLimit - pages) return false;
          uint32_t page = block * 64 + bit;
          if (count && page == spans[count - 1].first + spans[count - 1].second) {
            spans[count - 1].second += len;
          } else {
            if (count == kRanges) return false;
            spans[count++] = {page, len};
          }
          pages += len;
          need &= ~(((uint64_t(1) << len) - 1) << bit);
        }
      }
    }
    for (uint32_t i = 0; i < count; ++i) {
      auto [page, len] = spans[i];
      if (!readable(page, page + len - 1)) return false;
    }
    return true;
  }
};

}  // namespace xe::gpu
#endif  // XENIA_GPU_GEOMETRY_GAPS_H_
