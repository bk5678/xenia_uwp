/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_D3D12_BOUND_TRIANGLE_H_
#define XENIA_GPU_D3D12_BOUND_TRIANGLE_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xe::gpu::d3d12 {

// Only single-instance indexed triangles with zero vertex and instance base.
// The low byte of a D3D12 constant buffer address is always zero. Store the
// root index there to keep all new bindings and their draw in one record.
struct BoundTriangle {
  static constexpr uint32_t kMaxBindings = 5;

  struct Layout {
    uint32_t bytes = 0;

    uint32_t Add(uint32_t size) {
      const uint32_t offset = bytes;
      bytes += (size + 255u) & ~255u;
      return offset;
    }
  };

  static uint64_t Draw(uint32_t count, uint32_t start) {
    return (uint64_t(start) << 32) | count;
  }

  // Only for the direct non-exporting R16 triangle-list path. No tessellation,
  // restart, per-draw primitive IDs or shader side effects. All guest draws
  // still go through residency, state and binding validation independently.
  // An unchanged binding set and exactly contiguous complete triangles can
  // share one DrawIndexedInstanced. Never edit bytes visible to a replay worker.
  struct Tail {
    size_t begin = 0;
    size_t end = 0;

    bool Extend(void* data, size_t bytes, size_t published, size_t header,
                uint32_t count, uint32_t start, uint32_t bindings) const {
      if (bindings || !end || bytes != end || published > begin ||
          !count || count % 3 || count > UINT16_MAX) {
        return false;
      }
      auto* previous = static_cast<uint8_t*>(data) + begin + header;
      uint64_t value;
      std::memcpy(&value, previous, sizeof(value));
      const uint32_t n = uint32_t(value);
      const uint32_t first = uint32_t(value >> 32);
      if (!n || n % 3 || n > UINT16_MAX - count ||
          uint64_t(first) + n != start ||
          uint64_t(start) + count > (uint64_t(1) << 28)) {
        return false;
      }
      value = Draw(n + count, first);
      std::memcpy(previous, &value, sizeof(value));
      return true;
    }
  };

  template <typename Commands>
  static void Execute(Commands* list, const uint64_t* data, uint32_t words,
                      bool drawable) {
    // Root updates still take effect when the current pipeline is missing.
    for (uint32_t n = 1; n < words; ++n) {
      const uint64_t view = data[n];
      list->SetGraphicsRootConstantBufferView(uint32_t(view & 255),
                                               view & ~uint64_t(255));
    }
    if (drawable) {
      list->DrawIndexedInstanced(uint32_t(data[0]), 1,
                                 uint32_t(data[0] >> 32), 0, 0);
    }
  }
};

}  // namespace xe::gpu::d3d12

#endif  // XENIA_GPU_D3D12_BOUND_TRIANGLE_H_
