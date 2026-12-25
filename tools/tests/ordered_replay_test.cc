#include "src/xenia/gpu/d3d12/ordered_replay.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <random>

int main() {
  std::array<uint64_t, 32768> data{};
  uint64_t expected = 0;
  size_t cursor = 0;
  uint64_t consumed = 0;
  auto consume = [&](size_t begin, size_t end) {
    assert(begin == cursor && end >= begin && end <= data.size());
    while (cursor < end) {
      consumed = (consumed * 31) ^ data[cursor++];
    }
  };
  std::mt19937 random(0x4156081C);
  {
    xe::gpu::d3d12::OrderedReplay worker(consume);
    for (unsigned frame = 0; frame < 3000; ++frame) {
      const size_t n = random() % data.size();
      cursor = 0;
      for (size_t i = 0; i < n; ++i) {
        data[i] = random();
        expected = (expected * 31) ^ data[i];
        if ((data[i] & 1023) == 0) worker.Publish(i + 1);
      }
      consume(worker.Drain(), n);
      assert(expected == consumed && cursor == n);
      assert(worker.Drain() == 0);
    }
    cursor = 0;
    worker.Publish(data.size());
  }
  assert(cursor == data.size());
}
