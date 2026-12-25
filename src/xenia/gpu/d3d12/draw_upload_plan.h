#ifndef XENIA_GPU_D3D12_DRAW_UPLOAD_PLAN_H_
#define XENIA_GPU_D3D12_DRAW_UPLOAD_PLAN_H_

#include <cstdint>
#include <cstring>
#include <vector>

namespace xe::gpu::d3d12 {

// Input is a half-open float4 interval within a single 256-register bank.
inline bool UsesFloatRange(const uint64_t* bitmap, uint32_t first,
                           uint32_t end) {
  if (first >= end) return false;
  const uint32_t last = end - 1;
  const uint32_t a = first >> 6, b = last >> 6;
  const uint64_t lo = UINT64_MAX << (first & 63);
  const uint64_t hi = UINT64_MAX >> (63 - (last & 63));
  if (a == b) return (bitmap[a] & lo & hi) != 0;
  if ((bitmap[a] & lo) || (bitmap[b] & hi)) return true;
  for (uint32_t i = a + 1; i < b; ++i) {
    if (bitmap[i]) return true;
  }
  return false;
}

// The vertex and pixel banks are adjacent. Never scan across the boundary.
// Both the first and last vector may have only one component written.
inline bool TouchesFloatBank(const uint64_t* bitmap, uint32_t bank,
                             uint32_t component, uint32_t count) {
  if (!count) return false;
  const uint32_t first = component / 4;
  const uint32_t end = (component + count + 3) / 4;
  if (first >= bank + 256 || end <= bank) return false;
  return UsesFloatRange(bitmap, first > bank ? first - bank : 0,
                        end < bank + 256 ? end - bank : 256);
}

// Shader analysis fixes the bitmap for the shader lifetime. Build a compact
// copy schedule on first use, on the command processor thread only.
class FloatUploadPlan {
 public:
  void Copy(const uint64_t* bitmap, const void* source, uint8_t* target) {
    if (!ready_) Prepare(bitmap);
    auto* bytes = static_cast<const uint8_t*>(source);
    for (const auto& run : runs_) {
      if (run.bytes == 16) {
        std::memcpy(target, bytes + run.offset, 16);
      } else {
        std::memcpy(target, bytes + run.offset, run.bytes);
      }
      target += run.bytes;
    }
  }

 private:
  void Prepare(const uint64_t* bitmap) {
    auto used = [bitmap](uint32_t i) {
      return (bitmap[i >> 6] >> (i & 63)) & 1;
    };
    uint32_t i = 0;
    while (i < 256) {
      if (!used(i)) {
        ++i;
        continue;
      }
      const uint32_t first = i++;
      while (i < 256 && used(i)) ++i;
      runs_.push_back({uint16_t(first * 16), uint16_t((i - first) * 16)});
    }
    ready_ = true;
  }
  struct Span {
    uint16_t offset, bytes;
  };
  std::vector<Span> runs_;
  bool ready_ = false;
};

// A shared index view can cover multiple draws. Check the full address range
// so an unaligned buffer, overflow or overrun always takes the old path.
inline bool SharedIndexOffset(uint32_t offset, uint32_t width, uint32_t count,
                              uint32_t capacity, uint32_t& first) {
  if ((width != 2 && width != 4) || (offset & (width - 1)) ||
      offset > capacity || count > (capacity - offset) / width) {
    return false;
  }
  first = offset / width;
  return true;
}

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_DRAW_UPLOAD_PLAN_H_
