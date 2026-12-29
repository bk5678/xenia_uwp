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

int main() {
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
