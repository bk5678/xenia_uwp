// Standalone C++20 regression test for the dedicated XMA worker.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "xenia/apu/xma_ready_contexts.h"
#include <array>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <random>
#include <thread>

using xe::apu::XmaReadyContexts;
constexpr uint32_t kTitle = 0x4156081C;
constexpr unsigned kContexts = XmaReadyContexts::kWords * 32;

static void Start(XmaReadyContexts& ready) {
  ready.Configure(kTitle, true, false);
  unsigned next = 0;
  assert(ready.active());
  assert(!ready.Drain([&](unsigned id) {
    assert(id == next++);
    return false;
  }));
  assert(next == kContexts);
}

int main() {
  XmaReadyContexts ready;
  auto unexpected = [](unsigned) { assert(false); return false; };
  assert(!ready.active());
  for (unsigned f = 0; f < 7; ++f) {
    ready.Configure(kTitle + !(f & 1), (f & 2) != 0, !(f & 4));
    assert(!ready.active());
    ready.Publish(0, 1);
    assert(!ready.Drain(unexpected));
  }
  Start(ready);
  for (unsigned i = 0; i < kContexts; ++i) {
    ready.Publish(i / 32, 1u << (i % 32));
    unsigned count = 0;
    assert(ready.Drain([&](unsigned n) {
      assert(i == n && !count++);
      ready.Publish(n / 32, 1u << (n % 32));
      return true;
    }));
    assert(count == 1);
    assert(ready.Drain([&](unsigned n) { assert(n == i); return true; }));
    assert(!ready.Drain(unexpected));
  }

  // Compare the visit set and order to an exhaustive enabled-context scan.
  std::mt19937 rng(787);
  uint64_t calls = 0;
  for (unsigned i = 0; i < 50000; ++i) {
    std::array<uint32_t, 10> kicked{};
    for (unsigned j = 0; j <= (i % 13); ++j) {
      unsigned word = rng() % 10;
      uint32_t bits = (i % 3) ? rng() : (1u << (rng() % 32));
      if (!(i % 523)) bits = 0;
      ready.Publish(word, bits);
      kicked[word] |= bits;
    }
    unsigned pos = 0;
    auto next = [&] {
      while (pos < kContexts && !(kicked[pos/32] & (1u << (pos%32)))) ++pos;
      return pos;
    };
    bool expected = next() < kContexts;
    bool result = ready.Drain([&](unsigned id) {
      assert(next() == id);
      ++pos;
      ++calls;
      return true;
    });
    assert(next() == kContexts && expected == result);
    assert(!ready.Drain(unexpected));
  }

  // Three concurrent issuers share registers, but never the same outstanding
  // context. Like the emulator, each issuer waits for worker completion.
  std::array<std::atomic<unsigned>, kContexts> requested{}, done{};
  std::mutex mutex;
  std::condition_variable cv;
  bool wake = false, stop = false;
  auto signal = [&](bool ending) {
    {
      std::lock_guard guard(mutex);
      wake = true;
      stop = ending;
    }
    cv.notify_one();
  };
  std::thread worker([&] {
    auto submit = [&](unsigned id) {
      const auto num = requested[id].load();
      assert(num == done[id].load() + 1);
      done[id].store(num);
      done[id].notify_one();
      return true;
    };
    for (;;) {
      std::unique_lock lock(mutex);
      assert(cv.wait_for(lock, std::chrono::seconds(15), [&]{return wake;}));
      if (stop) return;
      wake = false;
      lock.unlock();
      while (ready.Drain(submit)) {}
    }
  });
  constexpr unsigned kCount = 20000;
  std::thread producers[3];
  for (unsigned p = 0; p < 3; ++p) {
    producers[p] = std::thread([&, p] {
      std::mt19937 pick(1729 + p);
      for (unsigned i = 0; i < kCount; ++i) {
        unsigned id = p + 3 * (pick() % ((kContexts + 2 - p) / 3));
        unsigned old = requested[id].fetch_add(1);
        ready.Publish(id / 32, 1u << (id % 32));
        signal(false);
        done[id].wait(old);
        assert(done[id].load() == old + 1);
      }
    });
  }
  for (auto& producer : producers) producer.join();
  signal(true);
  worker.join();
  unsigned total = 0;
  for (unsigned i = 0; i < kContexts; ++i) {
    assert(requested[i] == done[i]);
    total += done[i];
  }
  assert(total == 3*kCount && !ready.Drain(unexpected));
  ready.Configure(0, false, false);
  assert(!ready.active());
  Start(ready);
  std::printf("PASS 320 re-kicks, %llu ordered visits, %u threaded completions\n",
              static_cast<unsigned long long>(calls), total);
}
