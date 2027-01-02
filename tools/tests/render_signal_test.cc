// Released under the BSD license. See LICENSE for details.
#include "xenia/apu/audio_flow.h"
#include "xenia/apu/render_signal.h"

#include <array>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

using Signal = xe::apu::RenderSignal;
using Block = std::array<float, Signal::kChannels * Signal::kFrames>;

int main() {
  Signal s;
  Block b{}, p{};
  s.Prepare(b.data(), true);
  s.Observe(b.data(), p.data(), 2);
  s.Commit();
  auto a = s.Take();
  assert(a.packets == 1 && a.silent == 1 && a.repeated == 0 && a.active == 0);
  constexpr float mix[6][2] = {{.375f, 0}, {0, .375f}, {.25f, .25f},
                               {.125f, .125f}, {.25f, 0}, {0, .25f}};
  for (unsigned c = 0; c < 6; ++c) {
    for (float polarity : {-1.f, 1.f}) {
      b.fill(0);
      for (unsigned n = 0; n < Signal::kFrames; ++n) {
        b[n * 6 + c] = polarity;
      }
      p = b;
      s.Prepare(b.data(), false);
      assert(b == p);
      s.Observe(b.data(), p.data(), 6);
      s.Commit();
      assert(s.Take().repeated == 1);
      s.Prepare(b.data(), true);
      for (unsigned n = 0; n < Signal::kFrames; ++n) {
        assert(b[n * 2] == polarity * mix[c][0]);
        assert(b[n * 2 + 1] == polarity * mix[c][1]);
      }
      s.Observe(b.data(), nullptr, 2);
      s.Commit();
      a = s.Take();
      assert(a.active == 256 && a.jumps == 0 && !a.silent && !a.edges);
    }
  }
  for (float v : {-1.f, 1.f}) {
    b.fill(v);
    s.Prepare(b.data(), true);
    for (unsigned i = 0; i < 512; ++i) assert(b[i] == v);
    s.Discard();
  }
  b.fill(0);
  b[0] = std::numeric_limits<float>::quiet_NaN();
  b[1] = std::numeric_limits<float>::infinity();
  b[2] = -b[1];
  b[3] = 128.f;
  b[4] = -128.f;
  b[5] = 1.2f;
  s.Prepare(b.data(), true);
  s.Observe(b.data(), nullptr, 2);
  s.Commit();
  a = s.Take();
  assert(a.invalid == 3 && a.over == 3 && a.packets == 1);
  assert(b[0] == -.125f && b[1] > 0 && b[1] < .5f);
  assert(s.Take().packets == 0);

  // Observe packet boundary discontinuities separately from rapid changes
  // inside the same packet. Simulate a failed submission before retrying.
  b.fill(-1);
  p.fill(1);
  s.Prepare(b.data(), false);
  s.Observe(b.data(), p.data(), 6);
  s.Discard();
  s.Prepare(b.data(), false);
  s.Observe(b.data(), p.data(), 6);
  s.Commit();
  a = s.Take();
  assert(a.packets == 1 && a.edges == 1 && a.jumps == 0);
  b[12] = 1.0f;
  s.Prepare(b.data(), false);
  s.Observe(b.data(), p.data(), 6);
  s.Commit();
  assert(s.Take().jumps == 2);
  // Failed submissions must not move boundaries or change run lengths.
  Signal t;
  b.fill(.05f);
  p.fill(-.05f);
  t.Prepare(b.data(), false);
  t.Observe(b.data(), p.data(), 6);
  t.Discard();
  t.Prepare(b.data(), false);
  t.Observe(b.data(), p.data(), 6);
  t.Commit();
  a = t.Take();
  assert(a.seams == 1 && a.adjacent == 255 && a.internal_delta == 0);
  assert(a.edge_delta > .019 && a.edge_delta < .021);
  assert(a.energy > 1.27 && a.energy < 1.29);

  using Flow = xe::apu::AudioFlow;
  Flow run;
  uint8_t raw[260] = {};
  assert(Flow::Empty(raw + 1, 256));
  for (unsigned i = 0; i < 257; ++i) {
    raw[1 + i] = 1;
    assert(Flow::Empty(raw + 1, i));
    assert(!Flow::Empty(raw + 1, i + 1));
    raw[1 + i] = 0;
  }
  for (int i = 0; i < 1024; ++i) run.Push(i % 15 >= 2);
  auto r = run.Take();
  assert(r.starts == 69 && r.zeros == 886 && r.after13 == 68);
  assert(r.longest_quiet == 13 && r.longest_active == 2 && r.adjacent == 69);
  for (int i = 1024; i < 2048; ++i) run.Push(i % 15 >= 2);
  r = run.Take();
  assert(r.starts == 68 && r.zeros == 888 && r.after13 == 68);
  Flow cadence;
  for (int i = 0; i < 1024; ++i) cadence.Push(i % 15 != 0 && i % 15 != 7);
  r = cadence.Take();
  assert(r.zeros == 887 && r.after6 == 68 && r.after7 == 68);
  assert(r.longest_quiet == 7 && r.longest_active == 1 && !r.adjacent);
  std::puts("PASS raw PCM tests, long runs, separated gaps, seam energy");
  std::puts("PASS six planes, stereo packing, silence, repeats, invalid input, "
            "peaks, polarity, channel isolation, packet continuity and retry");
}
