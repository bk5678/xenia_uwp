// Released under the BSD license in LICENSE.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include "xenia/apu/xma_progress.h"
// Windows RPC headers can precede the audit header in the UWP build.
#define small char
#include "xenia/base/mixer_audit.h"
#undef small

int main() {
  namespace m = xe::mixer_audit;
  namespace x = xe::apu::xma_progress;
  using x::Encoded;
  Encoded live{}, result{};
  for (unsigned i = 0; i != live.size(); ++i) live[i] = i;
  result = live;
  for (unsigned i = 0; i != live.size(); ++i) result[i] |= 0xFF000000;
  for (uint32_t cursor = 0; cursor != 32; ++cursor) {
    // Cursor movement after merge but before completion.
    live[9] = 0xABCD0000 | cursor;
    x::Commit(live.data(), result);
    assert(live[9] == (0xABCD0000 | cursor));
    for (unsigned i = 0; i != live.size(); ++i) {
      if (i == 9) continue;
      assert(live[i] == (i == 0 || i == 1 || i == 2 || i == 4 ? result[i] : i));
    }
  }
  x::Witness w;
  x::Counts c;
  std::array<uint8_t, 31 * 256> ring{};
  // No sound data is required. Use one arbitrary flag per block.
  for (unsigned i = 0; i < 30; ++i) ring[i * 256 + 255] = 0x81;
  for (unsigned n = 2; n <= 31; ++n) {
    w = {};
    c = {};
    w.Before(32, n, n-1, 1, ring.data(), c);
    w.Wrote(n-1, 2, ring.data());
    w.Before(32, n, 1, 1, ring.data(), c);
    if (n > 2) {
      assert(c.wraps == 1 && c.moved == 2 && c.known == 2);
      assert(c.cleared == (n == 31));
    }
    w.Before(33, n, 0, 1, ring.data(), c);
    assert(w.known == 0);
    w.Before(33, n, n, 1, ring.data(), c);
    assert(!w.blocks);
  }
  c = {};
  w.Before(44, 30, 0, 14, ring.data(), c);
  for (unsigned i = 0; i < 1024; ++i) {
    w.Wrote((i * 4) % 30, 4, ring.data());
    w.Before(44, 30, ((i + 1) * 4) % 30, (i * 4 + 12) % 30, ring.data(), c);
  }
  assert(c.moved == 4096 && c.delta4 == 1024 && c.known == c.nonzero &&
         c.nonzero == c.moved && !c.cleared && c.wraps == 136);

  m::Configure(true);
  m::Publish(319, 0x10000, 30, 28, 18, true);
  m::Publish(320, 0, 1, 0, 0, false);
  for (auto base : {0xA0000000u, 0xC0000000u, 0xE0000000u}) {
    for (unsigned i = 0; i < 30 * 256; ++i) {
      auto a = m::Locate(base + 0x10000u + i);
      assert(a.read_edge && !a.write_edge && a.source && a.physical && a.stereo);
      assert(bool(a.head_blocks) == (i < 1024));
    }
    assert(!m::Locate(base + 0x10000u + 30 * 256).source);
    assert(!m::Locate(base + 0xFFFFu).source);
  }
  assert(!m::Locate(0x90010000u).source);
  m::callback = true;
  std::thread other([] { assert(!m::callback); });
  other.join();
  auto trace = std::make_unique<m::Record>();
  m::next_site.store(2);
  for (unsigned i = 0; i < 2048; ++i) {
    auto* row = trace->Begin();
    if (row) {
      const bool quiet = (i / 16) % 2;
      row[0] = {8, 8, 0xC0010000, m::kLoad};
      row[1] = {4, quiet ? 0u : 4u, 0x100, m::kStore};
      assert(trace->Observe(quiet) == (i == 2032));
      assert(!trace->Observe(quiet));
    }
    trace->End();
    assert(trace->sites[0].last == 0);
  }
  assert(trace->counts[0].source_active == 64 && trace->counts[1].source_active == 64);
  assert(trace->counts[0].stores_active == 256 && !trace->counts[1].stores_active);
  trace->ResetWindow();
  assert(!trace->submissions && !trace->totals[0].hits[0]);
  auto v = std::make_unique<m::Voice>();
  unsigned windows = 0;
  for (int i = 0; i < 4097; ++i) {
    if (v->Finish(i & 1)) {
      assert(v->observed == 64);
      assert(v->record.counts[0].samples + v->record.counts[1].samples == 64);
      v->ResetWindow();
      ++windows;
    }
    if (auto* site = v->Start()) {
      assert(!site[0].count);
      site[0] = {4, 3, 0xC0010000, m::kLoad};
    }
  }
  assert(windows == 4 && v->windows == 4);
  v = std::make_unique<m::Voice>();
  for (int i = 0; i < 1024; ++i) {
    if (auto* site = v->Start()) {
      const bool short_read = (i / 16) % 2;
      site[0] = {short_read ? 1u : 256u, 1, 0xC0010010, m::kLeft, 1, 1};
      site[1] = {32, 10, 0, 64 + 8, short_read ? 4u : 0u, 0};
    }
    v->Finish(false);
  }
  assert(v->one_piece == 32 && v->split == 32);
  assert(v->segments[1].lane[0] == 0 && v->segments[1].lane[1] == 128);
  assert(v->segments[0].direct[0] == 32 && v->segments[0].direct[1] == 32);
  v->ResetWindow();
  assert(!v->segments[1].hits[1] && !v->segments[0].changes[1]);
  // The repair does not depend on diagnostic counters and applies only
  // on a translating mixer thread. Verify both opt-in gates.
  m::direct_lanes.store(true);
  m::compiling_voice = false;
  assert(!m::VoiceLanes());
  m::compiling_voice = true;
  assert(m::VoiceLanes());
  std::thread ordinary([] { assert(!m::VoiceLanes()); });
  ordinary.join();
  m::Configure(false);
  assert(m::VoiceLanes() && m::ObserveOrRoute());
  m::direct_lanes.store(false);
  assert(!m::VoiceLanes() && !m::ObserveOrRoute());
  assert(!m::Locate(0xC0010000).source);
  std::puts("PASS XMA cursor, wrap, stale completion and aggregate mixer probes");
}
