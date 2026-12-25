// Portable C++20 replay test. No D3D device required.
#include <array>
#include <cassert>
#include <cstdio>
#include <random>

#include "xenia/gpu/d3d12/bound_triangle.h"

namespace {
using xe::gpu::d3d12::BoundTriangle;

struct Commands {
  std::array<uint64_t, 6> trace{};
  uint32_t n = 0;
  void SetGraphicsRootConstantBufferView(uint32_t id, uint64_t address) {
    assert(!(address & 255) && id < 7 && n < BoundTriangle::kMaxBindings);
    trace[n++] = address | id;
  }
  void DrawIndexedInstanced(uint32_t count, uint32_t instances, uint32_t start,
                            int32_t base_vertex, uint32_t first_instance) {
    assert(instances == 1 && base_vertex == 0 && first_instance == 0);
    assert(n < trace.size());
    trace[n++] = (uint64_t(start) << 32) | count;
  }
  bool operator==(const Commands&) const = default;
};
}  // namespace

int main() {
  std::mt19937 rng(931338);
  constexpr uint32_t ids[] = {0, 1, 2, 5, 6};
  for (uint32_t pass = 0; pass < 200000; ++pass) {
    const bool ready = (pass & 32) != 0;
    const uint32_t mask = pass & 31;
    const uint32_t count = 3 * (1 + rng() % 21845);
    const uint32_t start = rng() & 0x0FFFFFFF;
    const uint64_t base = ((uint64_t(rng()) << 32) | rng()) & ~uint64_t(255);
    uint64_t record[6] = {BoundTriangle::Draw(count, start)};
    BoundTriangle::Layout layout;
    Commands reference, replay;
    uint32_t words = 1;
    uint32_t independent = 0;
    for (uint32_t i = 0; i < 5; ++i) {
      if (mask & (1u << i)) {
        auto bytes = uint32_t(1 + rng() % 4096);
        reference.SetGraphicsRootConstantBufferView(ids[i], base + independent);
        independent += ((bytes + 255) / 256) * 256;
        record[words++] = (base + layout.Add(bytes)) | ids[i];
      }
    }
    assert(layout.bytes == independent);
    if (ready) reference.DrawIndexedInstanced(count, 1, start, 0, 0);
    BoundTriangle::Execute(&replay, record, words, ready);
    assert(reference == replay);
  }
  std::puts("PASS 200000 records, all 32 binding sets and both pipeline states");
}
