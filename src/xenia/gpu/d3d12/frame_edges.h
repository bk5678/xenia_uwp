/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_D3D12_FRAME_EDGES_H_
#define XENIA_GPU_D3D12_FRAME_EDGES_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace xe::gpu::d3d12 {

// Describe potential 15/16 boundaries in guest and D3D state. This never
// reads back pixels, waits on a GPU fence, changes a clip or suppresses a
// pass. Partial resolves and split views may be intentional. Correlate flags
// with the corresponding guest swap, not the separate presentation clock.
struct FrameEdges {
  static constexpr uint8_t kClip = 1;
  static constexpr uint8_t kCopy = 2;
  static constexpr uint8_t kShortEdge = 4;
  static constexpr uint8_t kChecked = 8;
  uint8_t flags = 0;
  void Clip(float left, float width, float height, int x0, int x1) {
    if (left == 0 && width >= 480 && height >= 256 &&
        ((x0 == 0 && float(x1) * 16 == width * 15) ||
         (float(x0) * 16 == width * 15 && float(x1) >= width))) {
      flags |= kClip;
    }
  }
  void Copy(uint32_t pitch, uint32_t width, uint32_t height) {
    if (pitch >= 480 && height >= 256 && width * 16ull == pitch * 15ull) {
      flags |= kCopy;
    }
  }
  // Count already generated dispatch rows covering the last column
  // versus the preceding 1/16 of a wide EDRAM surface. The rectangles
  // are disjoint. Handle split rows, padded pitches and tiled origins.
  struct Tiles {
    uint32_t inner, edge, pitch;
    uint32_t inside_rows = 0, edge_rows = 0;
    Tiles(uint32_t columns, uint32_t stride)
        : inner(columns - 1 - columns / 16),
          edge(columns - 1), pitch(stride) {}
    void Add(uint32_t offset, uint32_t width, uint32_t height) {
      const uint32_t x = offset % pitch;
      if (inner - x < width) inside_rows += height;
      if (edge - x < width) edge_rows += height;
    }
  };
  void Count(const Tiles& rows) {
    flags |= kChecked;
    if (rows.edge_rows < rows.inside_rows) flags |= kShortEdge;
  }
};

template <size_t N>
struct EdgeWindow {
  FrameEdges current;
  std::array<uint8_t, N> history{};
  void Record(size_t count) {
    if (count && count <= N) history[count - 1] = current.flags;
    current = {};
  }
  std::string Mask() const {
    std::string result;
    result.reserve(N);
    for (uint8_t bits : history) {
      result.push_back("0123456789abcdef"[bits & 15]);
    }
    return result;
  }
};

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_FRAME_EDGES_H_
