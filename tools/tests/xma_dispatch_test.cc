// Portable C++20 tests of the opt-in synchronous XMA dispatch gate.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>

#include "xenia/apu/xma_dispatch.h"

int main() {
  using xe::apu::XmaDirectDispatch;
  constexpr uint32_t kTitle = 0x4156081C;
  XmaDirectDispatch d;
  auto unexpected = [](uint32_t) { assert(false); };
  assert(!d.TryKick(0, 1, unexpected));
  for (auto on : {true, false}) {
    for (auto supported : {true, false}) {
      d.Configure(kTitle, on, supported);
      assert(d.TryKick(0, 0, unexpected) == (on && supported));
      d.Configure(kTitle + 1, on, supported);
      assert(!d.TryKick(0, 7, unexpected));
    }
  }
  d.Configure(kTitle, true, true);
  std::mt19937 random(3281675);
  uint32_t pending = 0;
  for (uint32_t n = 0; n < 150000; ++n) {
    uint32_t base = (n % 10) * 32;
    uint32_t mask = n < 320 ? (1u << (n / 10)) : uint32_t(random());
    if (n == 321) mask = UINT32_MAX;
    uint32_t expected = mask;
    const bool ran = d.TryKick(
        base, mask,
        [&](uint32_t id) {
          assert(pending == mask);
          assert(expected && id < 320);
          assert(id == base + std::countr_zero(expected));
          expected &= expected - 1;
        },
        &pending);
    assert(ran && !expected && pending == mask);
  }

#if defined(_M_X64) || defined(__x86_64__)
  unsigned saved = _mm_getcsr();
  for (unsigned mode = 0; mode < 4; ++mode) {
    unsigned original = 0x1F80 | 0x8000 | (mode << 13) | 0x21;
    _mm_setcsr(original);
    d.TryKick(288, 1u << 31, [](uint32_t id) {
      assert(id == 319 && _mm_getcsr() == 0x1F80);
      _mm_setcsr(0x1F81);
    });
    assert(_mm_getcsr() == original);
  }
  _mm_setcsr(saved);
#endif

  std::array<uint64_t, 320> counts{};
  std::array<std::thread, 4> callers;
  std::atomic<unsigned> waiting = 0;
  d.SetPaused(true);
  for (auto& caller : callers) {
    caller = std::thread([&] {
      ++waiting;
      for (unsigned i = 0; i < 5000; ++i) {
        d.TryKick(i % 10 * 32, UINT32_MAX,
                  [&](uint32_t id) { ++counts[id]; }, &pending);
      }
    });
  }
  while (waiting.load() != callers.size()) std::this_thread::yield();
  for (auto count : counts) assert(count == 0);
  d.SetPaused(false);
  for (unsigned i = 0; i < 500; ++i) {
    d.SetPaused(true);
    auto snapshot = counts;
    std::this_thread::yield();
    assert(snapshot == counts);
    d.SetPaused(false);
  }
  for (auto& caller : callers) caller.join();
  for (auto count : counts) assert(count == 2000);
  d.Configure(0, true, true);
  assert(!d.TryKick(0, 1, unexpected));
  std::puts("PASS 150000 masks, 640000 shared context calls, pause and resume");
}
