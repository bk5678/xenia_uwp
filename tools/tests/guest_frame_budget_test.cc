// Exact deadline accounting across reports, with independent reference sums.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "xenia/gpu/d3d12/guest_swap_window.h"

using xe::gpu::d3d12::GuestFrameBudget;
using xe::gpu::d3d12::GuestSwapWindow;

struct Frame {
  uint32_t us, draws, uploads, pages;
};

static void Compare(const std::vector<Frame>& v) {
  GuestSwapWindow window;
  // Ignore work before the first timestamp.
  uint64_t now = 345671234567ull, uploads = 91, pages = 371;
  window.draws = 8420;
  assert(!window.AddSwap(double(now) / 1000., uploads, pages));
  for (size_t i = 0; i < v.size(); ++i) {
    const auto& f = v[i];
    now += f.us;
    uploads += f.uploads;
    pages += f.pages;
    window.draws += f.draws;
    const bool complete = window.AddSwap(double(now) / 1000., uploads, pages);
    assert(complete == ((i + 1) % 120 == 0));
    if (!complete) continue;
    uint32_t windows = 0, misses = 0, slow = 0, worst_window = 0;
    uint32_t worst_frame = 0;
    uint64_t td = 0, tu = 0, tp = 0, ld = 0, lu = 0, lp = 0;
    Frame worst{};
    for (size_t j = i + 1 - 120; j <= i; ++j) {
      const auto& r = v[j];
      if (r.us > worst_frame) {
        worst_frame = r.us;
        worst = r;
      }
      if (r.us * 35 > 1000000) ++slow;
      td += r.draws;
      tu += r.uploads;
      tp += r.pages;
      if (r.us * 30 > 1000000) {
        ld += r.draws;
        lu += r.uploads;
        lp += r.pages;
      }
      if (j < 34) continue;
      uint32_t span = 0;
      for (size_t k = j - 34; k <= j; ++k) span += v[k].us;
      ++windows;
      if (span > 1000000) ++misses;
      worst_window = std::max(worst_window, span);
    }
    const auto& report = window.budget.report;
    assert(report.over_target == slow && report.windows == windows);
    assert(report.misses == misses);
    assert(uint32_t(report.worst_window_ms * 1000 + .5) == worst_window);
    assert(uint32_t(report.worst_frame_ms * 1000 + .5) == worst_frame);
    assert(report.measured.draws == td && report.measured.uploads == tu);
    assert(report.measured.pages == tp && report.late.pages == lp);
    assert(report.late.draws == ld && report.late.uploads == lu);
    assert(report.worst.draws == worst.draws);
    assert(report.worst.uploads == worst.uploads);
    assert(report.worst.pages == worst.pages);
    window.StartNext();
    assert(!window.budget.report.windows && !window.budget.report.late.pages);
    uploads = pages = 0;
  }
}

static void ExactDeadlines() {
  using namespace std::chrono;
  using Deadline = xe::gpu::d3d12::GuestSwapDeadline;
  GuestSwapWindow window;
  uint64_t ticks = 3700000000000000ull;
  uint64_t up = 10, pages = 22;
  auto capture = [&]() {
    return window.AddTimedSwap(Deadline::Clock::time_point(
                                    nanoseconds(int64_t(ticks))),
                                up, pages);
  };
  window.draws = 99;
  assert(!capture());
  assert(!window.deadline.report.count && !window.deadline.first_failure);
  std::mt19937 gen(73573);
  uint64_t streak = 0;
  for (uint32_t block = 0; block < 2000; ++block) {
    uint32_t missed = 0;
    uint64_t peak = 0, longest = 0, ld = 0, lu = 0, lp = 0;
    std::string expected;
    for (uint32_t j = 0; j < 120; ++j) {
      uint64_t ns = 25000000;
      if (block == 1) ns = j == 119 ? 25000001 : 24999999;
      if (block == 2) ns = j == 0 ? 25000001 : 8000000;
      if (block == 3 || block == 4) ns = 39000000;
      if (block > 4) ns = 11000000u + gen() % 51000000u;
      const uint32_t d = gen() % 16000u, u = gen() % 1234u, p = u * 3;
      ticks += ns;
      window.draws += d;
      up += u;
      pages += p;
      assert(capture() == (j == 119));
      assert(window.deadline.interval == 120 * block + j + 1);
      const bool failed = ns > 25000000;
      assert(window.deadline.first_failure == (failed && !missed));
      if (failed) {
        ++missed;
        ld += d;
        lu += u;
        lp += p;
        longest = std::max(longest, ++streak);
      } else {
        streak = 0;
      }
      peak = std::max(peak, ns);
      if (j) expected.push_back(',');
      expected += std::to_string(ns);
    }
    const auto& r = window.deadline.report;
    assert(r.count == 120 && r.missed == missed && !r.invalid);
    assert(r.peak_ns == peak && r.longest == longest && r.Intervals() == expected);
    assert(r.late.draws == ld && r.late.uploads == lu && r.late.pages == lp);
    if (!block) assert(!r.missed);
    if (block == 1 || block == 2) assert(r.missed == 1);
    if (block == 2) assert(r.longest == 2);
    if (block == 4) assert(r.longest == 240);
    window.StartNext();
    window.draws = up = pages = 0;
    assert(!window.deadline.report.count && !window.deadline.report.missed);
  }
  assert(!capture() && window.deadline.report.invalid == 1);
  window = {};
  assert(!capture() && !window.deadline.interval);
  ticks += 25000001;
  assert(!capture() && window.deadline.first_failure);
  assert(window.deadline.report.missed == 1);
  std::puts("PASS 240000 exact deadline intervals including 25 ms plus one ns");
}

static void PresentIntervals() {
  using namespace std::chrono;
  using Meter = xe::PresentDeadline;
  Meter meter;
  auto now = Meter::Clock::time_point{};
  assert(!meter.Add({}, now));
  assert(meter.Add({1, 1}, now));
  uint64_t seq = 1;
  for (unsigned block = 0; block < 128; ++block) {
    uint64_t omitted = 0;
    for (unsigned j = 0; j < 120; ++j) {
      now += milliseconds(25);
      if (j == 0 || j == 119) now += nanoseconds(1);
      const uint64_t gap = (j % 7) == 0 ? 2u : 0u;
      assert(!meter.Add({1, seq}, now - nanoseconds(9)));
      assert(!meter.Add({}, now - nanoseconds(8)));
      seq += 1 + gap;
      omitted += gap;
      assert(meter.Add({1, seq}, now));
      assert(meter.report.count == j + 1);
      assert(meter.first_failure == (j == 0));
    }
    assert(meter.report.skipped == omitted && !meter.report.invalid);
    assert(meter.report.missed == 2 && meter.report.peak_ns == 25000001);
    assert(meter.report.longest == (block ? 2u : 1u));
    assert(meter.interval == 120ull * (block + 1));
    meter.StartNext();
  }
  assert(!meter.Add({1, seq - 2}, now));
  assert(meter.report.invalid == 1);
  assert(meter.Add({2, 4}, now) && !meter.interval);
  assert(meter.report.skipped == 3 && !meter.report.invalid);
  assert(meter.Add({2, 5}, now) && meter.report.invalid == 1);
  std::puts("PASS 15360 host intervals, skipped frames, repaints and resets");
}

int main() {
  PresentIntervals();
  ExactDeadlines();
  std::vector<Frame> v(360, {24000, 12, 2, 9});
  Compare(v);
  v[119] = {33334, 123, 22, 101};
  v[120] = {33333, 90, 4, 34};
  Compare(v);
  // A one-second window exactly on the target must pass, including
  // windows split across two log reports.
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = {28571u + uint32_t((i % 35) < 15), 144, 20, 80};
  }
  Compare(v);
  v[119].us += 1;
  Compare(v);
  v.resize(120000);
  std::mt19937 random(8321);
  for (auto& x : v) {
    x.us = 9000 + random() % 140000;
    x.draws = random() % 25000;
    x.uploads = random() % 2000;
    x.pages = x.uploads + random() % 3000;
  }
  Compare(v);
  std::puts("PASS 121440 frame deadlines, 35-frame windows, late and peak work");
}
