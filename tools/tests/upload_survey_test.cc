// Released under the BSD license in LICENSE.
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
#include "xenia/gpu/upload_survey.h"

int main() {
  using S = xe::gpu::UploadSurvey;
  S s;
  auto data = std::vector<uint8_t>(S::kStride * 4096, 0);
  auto block = data.data() + 59 * 4096;
  s.Begin(1, false);
  assert(!s.Time());
  s.Observe(0, S::kStride, data.data());
  assert(!s.Take().observed);
  s.Begin(1, true);
  assert(s.Time());
  for (unsigned i = 1; i < 61; ++i) assert(!s.Time());
  assert(s.Time());
  s.Observe(0, 59, data.data());
  s.Observe(60, S::kStride - 60, block + 4096);
  s.Observe(S::kPages - 1, 2, block);
  s.Observe(S::kPages, 1, block);
  assert(!s.Take().observed);
  s.Observe(0, S::kStride, data.data());
  auto stats = s.Take();
  assert(stats.observed == 1 && stats.again == 0);
  s.Begin(1, true);
  s.Observe(59, 1, block);
  ++block[4095];
  s.Observe(57, 4, data.data() + 57 * 4096);
  for (unsigned i = 0; i < 5; ++i) ++block[256 * i];
  s.Observe(59, 1, block);
  s.Part(3, true, 10, 20, 25, 40, 50);
  s.Part(4, false, 11, 20, 24, 40, 60);
  s.Part(1, true, 23, 20, 24, 40, 60);
  stats = s.Take();
  assert(stats.calls == 1 && stats.parts == 2 && stats.pages == 7);
  assert(stats.prepare == 19 && stats.protect == 9 && stats.transfer == 31 &&
         stats.finish == 30 && stats.peak == 49);
  assert(stats.recent == 3 && stats.recent_equal == 1 &&
         stats.few_edits == 1 && stats.other == 1);
  for (unsigned i = 0; i < 5; ++i) s.Begin(1, true);
  s.Observe(59, 1, block);
  stats = s.Take();
  assert(stats.equal == 1 && !stats.recent);
  s.Begin(2, true);
  s.Observe(59, 1, block);
  assert(!s.Take().again);
  for (unsigned j = 1; j <= S::kStride; ++j) {
    for (unsigned i = 0; i < 240; ++i) s.Begin(2, true);
    for (unsigned p = 0; p < S::kPages; p += S::kStride) {
      uint32_t n = std::min(S::kStride, S::kPages - p);
      s.Observe(p, n, data.data());
    }
    stats = s.Take();
    assert(stats.again == 0);
    assert(stats.observed == S::kEntries || stats.observed == S::kEntries - 1);
  }
  s.Begin(2, false);
  assert(!s.Time() && !s.Take().frames);
  std::puts("PASS rotating upload samples, all pages, sessions and phase timers");
}
