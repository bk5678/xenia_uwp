// Standalone regression test. Link with xenia/base/bit_stream.cc.
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

#include "xenia/base/bit_stream.h"

int main() {
  std::mt19937 rng(111120);
  size_t checked = 0;
  for (size_t size = 1; size < 196; ++size) {
    for (size_t alignment = 0; alignment < 8; ++alignment) {
      std::vector<uint8_t> data((size + 7) / 8 + alignment);
      for (auto& b : data) b = uint8_t(rng());
      auto* bytes = data.data() + alignment;
      xe::BitStream stream(bytes, size);
      for (size_t pos = 0; pos <= size; ++pos) {
        stream.SetOffset(pos);
        uint64_t reference = 0;
        for (size_t n = 0; n <= 57 && n + pos <= size; ++n) {
          if (n) {
            size_t bit = pos + n - 1;
            reference = (reference << 1) |
                        ((bytes[bit / 8] >> (7 - bit % 8)) & 1);
          }
          assert(stream.Peek(n) == reference && stream.offset_bits() == pos);
          ++checked;
        }
      }
    }
  }
  std::printf("PASS %zu packet lengths, positions and alignments\n", checked);
}
