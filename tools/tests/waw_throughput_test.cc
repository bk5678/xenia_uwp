#include "src/xenia/base/anchored_ticks.h"
#include "src/xenia/gpu/validated_range_cache.h"

#include <atomic>
#include <cassert>
#include <thread>
#include <vector>

int main() {
  xe::AnchoredTicks ticks;
  uint64_t t = 10;
  auto now = [&] { return t; };
  assert(!ticks.active());
  ticks.Publish(now, 100, 5, 1);
  assert(ticks.active() && ticks.Read(now) == 100);
  t = 12;
  assert(ticks.Read(now) == 110);
  ticks.Publish(now, 0, 5, 3);
  for (uint64_t i = 0; i < 10000; ++i) {
    t = 12 + i;
    assert(ticks.Read(now) == 110 + i * 5 / 3);
  }
  t = 12;
  assert(ticks.Read(now) == 110);
  t = UINT64_MAX - 3;
  xe::AnchoredTicks large;
  large.Publish([] { return uint64_t{0}; }, 0, 3, 7);
  assert(large.Read(now) == (t / 7) * 3 + (t % 7) * 3 / 7);

  // Deliberately race readers against changes in the speed ratio.
  xe::AnchoredTicks concurrent;
  std::atomic<uint64_t> timer{0};
  auto sample = [&] { return timer.fetch_add(1); };
  concurrent.Publish(sample, 0, 1, 1);
  xe::gpu::ValidatedRangeCache cache;
  std::atomic<bool> start{false};
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&] {
      while (!start.load()) std::this_thread::yield();
      uint64_t last = 0;
      for (int j = 0; j < 200000; ++j) {
        auto current = concurrent.Read(sample);
        assert(current >= last && current <= timer.load() * 5);
        last = current;
        // Neither pairing of these endpoints is ever inserted.
        assert(!cache.Contains(0, 65535));
        assert(!cache.Contains(1024, 131071));
      }
    });
  }
  start.store(true);
  for (int i = 0; i < 40000; ++i) {
    concurrent.Publish(sample, 0, i % 2 ? 5 : 1, i % 2 ? 1 : 3);
    cache.Insert(0, 131071);
    cache.Invalidate(1, 4);
    assert(!cache.Contains(0, 131071));
    cache.Insert(1024, 65535);
    cache.Clear();
  }
  for (auto& thread : threads) thread.join();
}
