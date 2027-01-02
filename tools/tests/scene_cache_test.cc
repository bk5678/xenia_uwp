// Released under the BSD license in LICENSE.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "xenia/base/scene_cache.h"
#include "xenia/base/frame_activity.h"

int main() {
  namespace s = xe::scene_cache;
  assert(!s::InRange(0, 4, 0x1000));
  assert(!s::InRange(0x103, 0x100, 0x200));
  assert(s::InRange(0x1C0, 0x100, 0x200));
  assert(!s::InRange(0x1C4, 0x100, 0x200));
  assert(!s::InRange(0xFFFFFFFC, 0, 0xFFFFFFFF));
  xe::frame_activity::Work<5> w;
  w.Record(0, 55, 0);
  w.Record(1, 110, 0);
  w.Record(2, 4000, 0);
  w.Record(3, 4412, 0);
  w.Record(4, 12, 0);
  w.Record(5, 9100, 0);
  for (unsigned i = 0; i < 7; ++i) {
    assert(s::Scene(w.DrawsAt(i)) == (i == 2 || i == 5));
  }
  std::array<uint8_t, 64> code{};
  for (unsigned i = 0; i < code.size(); ++i) code[i] = uint8_t(23 * i);
  const uint32_t tag = s::Tag(code.data(), 32);
  assert(tag && tag < (1u << 28));
  assert(tag != s::Tag(code.data(), 64));
  for (auto& b : code) {
    for (int bit = 0; bit < 8; ++bit) {
      b ^= uint8_t(1u << bit);
      assert(tag != s::Tag(code.data(), 32));
      b ^= uint8_t(1u << bit);
    }
  }
  s::Budget b;
  assert(b.Available(0) && !b.Available(s::kBudgetMs));
  for (; b.Available(0); ++b.selected) {}
  assert(b.selected == s::kMaxFunctions);
  std::puts("PASS scene gate, rollover, 512 entry changes and launch budget");
}
