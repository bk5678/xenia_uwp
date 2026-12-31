#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "xenia-canary-uwp/MenuTest.h"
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
