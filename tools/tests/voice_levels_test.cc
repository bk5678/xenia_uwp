// Released under the BSD license in LICENSE.
#include <array>
#include <cassert>
#include <cstdio>
#include <thread>
#include "xenia/apu/voice_levels.h"

int main() {
  xe::apu::VoiceLevels v[8];
  for (unsigned i = 0; i < 8; ++i) {
    assert(!v[i].Consume());
    v[i].Register(i % 2);
  }
  for (unsigned i = 0; i < 8; ++i) {
    assert(v[i].Consume() == (i % 2 ? UINT32_MAX : 0));
    assert(!v[i].Consume());
    v[i].Register(true);
    v[i].Register(false);
    assert(!v[i].Consume());
  }
  std::atomic<unsigned> won{0};
  v[0].Register(true);
  std::array<std::thread, 6> workers;
  for (auto& t : workers) t = std::thread([&]() {
    for (unsigned i = 0; i < 1000; ++i) if (v[0].Consume()) ++won;
  });
  for (auto& t : workers) t.join();
  assert(won == 1);
  std::puts("PASS voice initialization, unregister, per-client and race checks");
}
