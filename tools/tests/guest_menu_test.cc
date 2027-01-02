#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "xenia-canary-uwp/MenuTest.h"
#include "xenia/base/frame_activity.h"
#include "xenia/kernel/xam/relaunch_reason.h"

namespace fs = std::filesystem;
using namespace xe::kernel::xam::menu_test;
using xe::kernel::xam::ClassifyRelaunch;
int main() {
  const auto root = fs::temp_directory_path() /
                    ("guest-menu-test-" + std::to_string(Now()));
  assert(fs::create_directory(root));
  auto arm = [&]() { std::ofstream(root / "xenia-menu-check.txt") << "abc123ef"; };
  auto step = [&](unsigned n, std::string text) {
    auto path = root / ("xenia-menu-ABC123EF-" + std::to_string(n) + ".txt");
    std::ofstream(path, std::ios::binary) << text;
  };
  Session normal;
  assert(!normal.Begin(root, 1));
  assert(!normal.Read(kTitle, 2, false, true).connected);
  arm();
  assert(!normal.Begin(root, 2));
  Session test;
  assert(test.Begin(root, 3));
  assert(!fs::exists(root / "xenia-menu-check.txt"));
  assert(!test.Read(kTitle, 3, false, false).buttons);
  step(1, "STEP:D");
  assert(test.Read(kTitle, 4, false, true).buttons == 2);
  assert(test.Read(kTitle, 105, false, true).buttons == 2);
  assert(test.Read(kTitle, 108, false, true).buttons == 0);
  step(2, "STEP:A");
  assert(!test.Read(kTitle, 604, false, true).buttons);
  const auto a = test.Read(kTitle, 805, false, true);
  assert(a.step == 2 && a.buttons == 0x1000 && a.change == 4);
  assert(!test.Read(kTitle, 806, true, true).connected);
  assert(!test.active());
  for (int i = 0; i < 6; ++i) {
    Session one;
    arm();
    assert(one.Begin(root, 10));
    if (i == 0) assert(!one.Read(0, 10, false, true).connected);
    if (i == 1) assert(!one.Read(kTitle, 10 + kLifetimeMs, false, true).connected);
    if (i == 2 || i == 3 || i == 4) {
      step(1, i == 2 ? "STEP:Q" : i == 3 ? "STEP:A!" : "other");
      assert(!one.Read(kTitle, 10, false, true).connected);
    }
    if (i == 5) {
      for (unsigned j = 1; j <= kLimit; ++j) {
        step(j, "STEP:S");
        auto pulse = one.Read(kTitle, 1000u * j, false, true);
        assert(pulse.step == j && pulse.buttons == 0x10);
      }
      assert(!one.Read(kTitle, 1000u * (kLimit + 1), false, true).connected);
    }
    assert(!one.active());
  }
  // Reaching this test requires the strict solo menu sequence and delay.
  for (unsigned variant = 0; variant < 8; ++variant) {
    Session one;
    arm();
    assert(one.Begin(root, 0));
    constexpr const char* path = "SSDDAAA";
    for (unsigned j = 0; j < 7; ++j) {
      const char key = (j == 2 && variant == 1) ? 'U' : path[j];
      step(j + 1, std::string("STEP:") + key);
      assert(one.Read(kTitle, 1000u * (j + 1), false, true).step == j + 1);
    }
    step(8, "STEP:T");
    const unsigned t0 = variant == 2 ? 14999 : variant == 3 ? 127001 : 32000;
    const auto first = one.Read(kTitle, t0, false, true);
    if (variant >= 1 && variant <= 3) {
      assert(!first.connected && !one.active());
      continue;
    }
    assert(first.connected && first.step == 8 && first.phase == 1);
    assert(!first.look && !first.trigger && !first.buttons);
    auto p = one.Read(kTitle, t0 + 1500, false, true);
    assert(!p.step && !p.buttons && p.look == 29500 && p.phase == 2);
    if (variant == 4 || variant == 5) {
      p = one.Read(variant == 4 ? kTitle : 0, t0 + 2000, variant == 4, true);
      assert(!p.connected && !one.active());
      continue;
    }
    assert(one.Read(kTitle, t0 + 4500, false, true).look == -29500);
    assert(one.Read(kTitle, t0 + 7500, false, true).phase == 3);
    p = one.Read(kTitle, t0 + 8500, false, true);
    assert(p.phase == 4 && p.trigger == 255 && p.look == 29500);
    if (variant == 6) {
      assert(!one.Read(kTitle, t0 + 8501, true, true).connected);
      continue;
    }
    unsigned fired = 0, leading = 0;
    bool on = false;
    for (int t = 8500; t < 16000; ++t) {
      p = one.Read(kTitle, t0 + t, false, true);
      assert(p.connected && !p.buttons && !p.step);
      fired += p.trigger != 0;
      leading += !on && p.trigger;
      on = p.trigger != 0;
      if (t >= 14500) assert(!p.look && !p.trigger && p.phase == 5);
    }
    assert(leading == 8 && fired == 8 * 160);
    p = one.Read(kTitle, t0 + 16000, false, true);
    assert(!p.phase && !p.trigger && !p.look && p.connected);
    step(9, variant == 7 ? "STEP:T" : "STEP:S");
    p = one.Read(kTitle, t0 + 16801, false, true);
    if (variant == 7) assert(!p.connected);
    else assert(p.step == 9 && p.buttons == 0x10 && !p.look && !p.phase);
  }
  {
    namespace fa = xe::frame_activity;
    fa::Work<4> w;
    fa::MarkTest(2, false);
    w.Record(1, 100, fa::Take());
    fa::MarkTest(4, true);
    fa::Mark(fa::kActive);
    w.Record(2, 140, fa::Take());
    fa::MarkTest(2, false);
    fa::MarkTest(3, false);
    w.Record(3, 210, fa::Take());
    assert(w.HasTest() && w.TestPhases() == "2FX0");
    assert(w.Activity() == "0100" && w.Actions() == "0100");
    w.Reset();
    assert(!w.HasTest() && w.TestPhases() == "0000");
  }
  Session concurrent;
  arm();
  assert(concurrent.Begin(root, 10));
  step(1, "STEP:A");
  std::atomic<unsigned> seen{0};
  std::vector<std::thread> workers;
  for (int k = 0; k < 8; ++k) {
    workers.emplace_back([&]() {
      auto p = concurrent.Read(kTitle, 11, false, true);
      if (p.step) ++seen;
    });
  }
  for (auto& w : workers) w.join();
  assert(seen.load() == 1);
  for (std::string s : {"out of memory", "MT_ALLOC", "compile error",
                        "precache", "disk FULL", "script stack",
                        "stringtable", "bad asset", "unrelated"}) {
    std::vector<uint8_t> bytes(s.begin(), s.end()), wide;
    for (auto c : bytes) {
      wide.push_back(0);
      wide.push_back(c);
    }
    const std::string category = ClassifyRelaunch(bytes);
    assert(category == ClassifyRelaunch(wide));
    assert((category == "unclassified") == (s == "unrelated"));
  }
  assert(fs::is_empty(root));
  fs::remove(root);
}
