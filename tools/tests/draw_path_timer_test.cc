// Released under the BSD license in LICENSE.
#include "xenia/gpu/d3d12/draw_path_timer.h"

#include <array>
#include <cassert>
#include <cstdio>

using Timer = xe::gpu::d3d12::DrawPathTimer;
struct Clock {
  using time_point = std::chrono::time_point<Clock, std::chrono::nanoseconds>;
  static inline uint64_t reads = 0;
  static inline int64_t ticks = 0;
  static time_point now() {
    ++reads;
    return time_point(std::chrono::nanoseconds(ticks));
  }
};

int main() {
  Timer timer;
  Timer::Snapshot state{};
  auto snapshot = [&] { return state; };
  std::array<bool, 256> seen{};
  unsigned calls = 0, measured = 0, last = 0;
  // Include periodic audit traffic and a changing render pass.
  std::array<Timer::Cost, Timer::kCount> expected{};
  uint64_t trace = 0, reference = 0;
  for (unsigned i = 1; i <= 4000000; ++i) {
    const bool sample = timer.Due();
    const unsigned which = (i & 255u) == 1 ? unsigned(Timer::kAudit) : i % 7;
    const bool success = which != Timer::kFailed;
    const uint64_t delay = 37 + (i % 739);
    auto draw = [&] {
      ++calls;
      switch (which) {
        case Timer::kRun: ++state.hits; break;
        case Timer::kResume:
          ++state.hits; ++state.resumes; ++state.uploads; state.pages += 2;
          break;
        case Timer::kResident: ++state.residents; break;
        case Timer::kGeneral: break;
        case Timer::kUpload: ++state.uploads; state.pages += 3; break;
        case Timer::kAudit: ++state.checks; ++state.residents; break;
        case Timer::kFailed: ++state.uploads; ++state.pages; break;
      }
      Clock::ticks += int64_t(delay);
      trace = trace * 131 + uint64_t(i) * 11 + which;
      return success;
    };
    reference = reference * 131 + uint64_t(i) * 11 + which;
    const auto reads = Clock::reads;
    const auto pages = state.pages;
    const bool result = sample ? timer.Measure<Clock>(snapshot, draw) : draw();
    assert(result == success && trace == reference && calls == i);
    assert(Clock::reads - reads == 2 * uint64_t(sample));
    if (sample) {
      if (last) assert(i - last >= 512 && i - last < 1536);
      last = i;
      ++measured;
      seen[i & 255u] = true;
      auto& e = expected[which];
      ++e.n;
      e.ns += delay;
      e.peak = std::max(e.peak, delay);
      e.pages += state.pages - pages;
    }
    if (i % 50000 == 0) {
      const auto actual = timer.Consume();
      for (size_t j = 0; j < actual.size(); ++j) {
        assert(actual[j].n == expected[j].n && actual[j].ns == expected[j].ns);
        assert(actual[j].peak == expected[j].peak &&
               actual[j].pages == expected[j].pages);
      }
      expected = {};
    }
  }
  assert(measured > 3600 && measured < 4200);
  for (bool b : seen) assert(b);
  bool ok = timer.Measure<Clock>(snapshot, [&] { state = {}; return false; });
  assert(!ok);
  ok = timer.Measure<Clock>(snapshot, [&] { --Clock::ticks; return true; });
  assert(ok);
  for (const auto& c : timer.Consume()) assert(!c.n);
  std::printf("PASS draw timing: %u ordered callbacks, %u measured, "
              "all phases, no extra draws, no clocks on other calls\n",
              calls, measured);
}
