// Released under the BSD license in LICENSE.
#include <cassert>
#include <cstdio>
#include <thread>
#include "xenia/base/guest_cost.h"
int main() {
  using namespace xe::guest_cost;
  Begin(false);
  { Scope off(kRead); }
  assert(!Take(kRead).calls);
  Begin(true);
  {
    Scope a(kRead);
    Begin(true);
  }
  assert(!Take(kRead).calls);
  auto run = []() {
    for (int i = 0; i < 10000; ++i) {
      Scope a(kRead);
      if (i & 1) { Scope b(kTranslate); }
    }
  };
  std::thread t(run);
  run();
  t.join();
  assert(Take(kRead).calls == 20000);
  assert(!Take(kRead).calls);
  assert(Take(kTranslate).calls == 10000);
  assert(!Take(kTexture).calls);
  Begin(false);
  std::puts("PASS aggregate translation and file timing, thread and session boundaries");
}
