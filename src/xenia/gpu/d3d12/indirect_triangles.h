/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_INDIRECT_TRIANGLES_H_
#define XENIA_GPU_D3D12_INDIRECT_TRIANGLES_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xe::gpu::d3d12 {

// Only consecutive, already validated bound triangle records can participate.
// Keep the direct records untouched until an entire indirect group is ready.
struct IndirectTriangles {
  static constexpr uint32_t kDraws = 8;
  static constexpr uint32_t kSlots[] = {0, 1, 2, 5, 6};
  using Views = std::array<uint64_t, 5>;

  // Five 256-byte aligned root CBV addresses, then DRAW_INDEXED, then
  // padding. The argument stride is identical on the CPU and the device.
  struct Step {
    Views views;
    uint32_t count, instances, start;
    int32_t base;
    uint32_t first_instance, padding;
  };
  static_assert(sizeof(Step) == 64 && offsetof(Step, count) == 40);
  using Arguments = std::array<Step, kDraws>;
  static_assert(sizeof(Arguments) == kDraws * 64);

  struct Pending {
    uint32_t count = 0;
    size_t offsets[kDraws + 1]{};
    Views initial{};

    // A gap means there was a state change, query, barrier or other command.
    // Published bytes are owned by the replay worker even if it hasn't read
    // them yet. Never read or compact across that boundary.
    bool Add(size_t begin, size_t end, size_t published, const Views& current) {
      if (count && (count == kDraws || offsets[count] != begin ||
                    published > offsets[0])) {
        count = 0;
      }
      if (published > begin || begin >= end) {
        count = 0;
        return false;
      }
      if (!count) {
        initial = current;
        offsets[0] = begin;
      }
      offsets[++count] = end;
      return count == kDraws;
    }

    // Read the original command data, never the GPU upload mapping. A
    // neighboring draw may have extended an index count in place. Every
    // binding touched in a record is applied before that draw.
    bool Pack(const uint8_t* stream, size_t bytes, size_t published,
              size_t header, const Views& current, Arguments& out,
              uint32_t& updates) const {
      if (count != kDraws || offsets[0] < published ||
          offsets[kDraws] != bytes) return false;
      Views views = initial;
      for (uint64_t v : views) {
        if (!v || (v & 255)) return false;
      }
      updates = 0;
      for (uint32_t i = 0; i < kDraws; ++i) {
        size_t begin = offsets[i], end = offsets[i + 1];
        if (end > bytes || begin >= end || end - begin <= header) return false;
        const size_t length = end - begin - header;
        if ((length & 7) || length > 6 * sizeof(uint64_t)) return false;
        const uint8_t* p = stream + begin + header;
        uint64_t draw;
        std::memcpy(&draw, p, sizeof(draw));
        for (size_t j = 8; j < length; j += 8) {
          uint64_t word;
          std::memcpy(&word, p + j, sizeof(word));
          uint32_t root = uint32_t(word & 255);
          uint32_t slot = root <= 2 ? root : root - 2;
          uint64_t address = word & ~uint64_t(255);
          if (!address || slot >= views.size() || kSlots[slot] != root) {
            return false;
          }
          views[slot] = address;
          ++updates;
        }
        const uint32_t n = uint32_t(draw);
        const uint32_t first = uint32_t(draw >> 32);
        if (!n || n > UINT16_MAX || uint64_t(first) + n > (uint64_t(1) << 28)) {
          return false;
        }
        out[i] = {views, n, 1u, first, 0, 0u, 0u};
      }
      return views == current;
    }
  };

  template <typename List, typename Signature, typename Buffer>
  static void Replay(List* list, Signature* signature, Buffer* buffer,
                     uint64_t offset, const Views& last, bool drawable) {
    if (drawable) {
      list->ExecuteIndirect(signature, kDraws, buffer, offset, nullptr, 0);
    }
    // ExecuteIndirect resets root views in the signature. The direct
    // stream leaves the last set bound, also when the PSO isn't ready.
    for (uint32_t i = 0; i < last.size(); ++i) {
      list->SetGraphicsRootConstantBufferView(kSlots[i], last[i]);
    }
  }
};

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_INDIRECT_TRIANGLES_H_
