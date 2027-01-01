// Released under the BSD license in LICENSE.
#ifndef XENIA_GPU_D3D12_DRAW_PATH_TIMER_H_
#define XENIA_GPU_D3D12_DRAW_PATH_TIMER_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>

namespace xe::gpu::d3d12 {

// A sampled draw executes the production dispatch exactly once. Classify it
// AFTER it returns, using counters that the draw already maintains. These are
// wall-clock costs of issuing commands, not graphics hardware timestamps.
class DrawPathTimer {
 public:
  enum Path : uint32_t { kRun, kResume, kResident, kGeneral, kUpload,
                         kAudit, kFailed, kCount };
  struct Snapshot {
    uint64_t hits, resumes, residents, checks, uploads, pages;
  };
  struct Cost {
    uint64_t n = 0, ns = 0, peak = 0, pages = 0;
  };
  using Report = std::array<Cost, kCount>;

  // A fixed period can repeatedly select the same pass or a forced
  // verification draw. Keep the counter running across reporting windows.
  bool Due() {
    if (--left_) return false;
    seed_ ^= seed_ << 13;
    seed_ ^= seed_ >> 17;
    seed_ ^= seed_ << 5;
    left_ = 512 + (seed_ & 1023);
    return true;
  }
  template <typename Clock = std::chrono::steady_clock, typename SnapshotFn,
            typename Draw>
  bool Measure(SnapshotFn snapshot, Draw draw) {
    const Snapshot start = snapshot();
    const auto before = Clock::now();
    const bool ok = draw();
    const auto after = Clock::now();
    const Snapshot end = snapshot();
    // Do not misclassify a counter reset during a device or session change.
    if (end.hits < start.hits || end.resumes < start.resumes ||
        end.residents < start.residents || end.checks < start.checks ||
        end.uploads < start.uploads || end.pages < start.pages ||
        after < before) return ok;
    const uint64_t elapsed = uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(after - before)
            .count());
    const Path path =
        !ok ? kFailed
            : end.checks != start.checks ? kAudit
            : end.resumes != start.resumes ? kResume
            : end.uploads != start.uploads ? kUpload
            : end.hits != start.hits ? kRun
            : end.residents != start.residents ? kResident
            : kGeneral;
    auto& c = costs_[path];
    ++c.n;
    c.ns += elapsed;
    c.peak = std::max(c.peak, elapsed);
    c.pages += end.pages - start.pages;
    return ok;
  }
  Report Consume() {
    auto report = costs_;
    costs_ = {};
    return report;
  }

 private:
  uint32_t left_ = 497;
  uint32_t seed_ = 0xc67ab519;
  Report costs_{};
};

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_DRAW_PATH_TIMER_H_
