#include "src/xenia/gpu/d3d12/draw_upload_plan.h"
#include <array>
#include <cassert>
#include <random>

using namespace xe::gpu::d3d12;
int main() {
  std::mt19937 rng(0x4156081C);
  std::array<uint8_t, 4096> source{};
  std::array<uint8_t, 4112> packed{}, reference{};
  for (unsigned n = 0; n < 20000; ++n) {
    uint64_t bitmap[4] = {};
    for (auto& word : bitmap) {
      word = (uint64_t(rng()) << 32) | rng();
      if (n % 5 == 0) word = UINT64_MAX;
      if (n % 5 == 1) word = 0;
      if (n % 5 == 2) word = UINT64_C(0x5555555555555555);
    }
    const uint32_t first = rng() % 2048;
    const uint32_t len = rng() % (2049 - first);
    for (uint32_t bank : {0u, 256u}) {
      bool touched = false;
      for (uint32_t c = first; c < first + len; ++c) {
        const uint32_t v = c / 4 - bank;
        if (v < 256 && ((bitmap[v / 64] >> (v % 64)) & 1)) touched = true;
      }
      assert(touched == TouchesFloatBank(bitmap, bank, first, len));
    }
    FloatUploadPlan plan;
    for (int rep = 0; rep < 2; ++rep) {
      for (size_t j = 0; j < source.size(); ++j) source[j] = uint8_t(j + rep);
      reference.fill(93);
      packed.fill(93);
      int pos = 0;
      for (unsigned c = 0; c < 256; ++c) {
        if ((bitmap[c / 64] >> (c % 64)) & 1) {
          std::memcpy(reference.data() + pos, source.data() + 16 * c, 16);
          pos += 16;
        }
      }
      plan.Copy(bitmap, source.data(), packed.data());
      assert(reference == packed);
    }
    for (uint32_t width : {2u, 4u}) {
      constexpr uint32_t capacity = 1u << 29;
      uint32_t offset = rng() % (capacity + 16);
      uint32_t count = n % 2 ? rng() % 65536 : rng();
      uint32_t result = 0;
      bool ok = SharedIndexOffset(offset, width, count, capacity, result);
      assert(ok == (offset % width == 0 &&
                    uint64_t(offset) + uint64_t(count) * width <= capacity));
      if (ok) assert(uint64_t(result) * width == offset);
    }
  }
  uint64_t edges[4] = {1, 1, 1, UINT64_C(1) << 63};
  assert(TouchesFloatBank(edges, 0, 1023, 2));
  assert(TouchesFloatBank(edges, 256, 1023, 2));
  assert(!TouchesFloatBank(edges, 256, 1023, 1));
  assert(!TouchesFloatBank(edges, 0, 1024, 1));
  assert(TouchesFloatBank(edges, 0, 255, 2));
}
