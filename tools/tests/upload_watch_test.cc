// Standalone reference comparison for watched upload mappings.
#include "xenia/base/upload_watch.h"
#include "xenia/gpu/upload_timing.h"
#include "xenia/gpu/upload_watch_batch.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cstdio>
#include <random>

namespace {
uint64_t cases = 0, completed = 0, skipped = 0, examined = 0, baseline = 0;
struct Outcome {
  uint64_t flags, protect = 0, starts = 0, ends = 0;
  bool operator==(const Outcome&) const = default;
  void Protect(uint32_t first, uint32_t count) {
    const uint32_t bit = first & 63;
    assert(count && bit + count <= 64);
    const uint64_t mask = (UINT64_MAX >> (64 - count)) << bit;
    assert(!(protect & mask));
    starts |= UINT64_C(1) << bit;
    ends |= UINT64_C(1) << (bit + count - 1);
    protect |= mask;
  }
};

void Check(uint32_t a, uint32_t b, uint32_t host_shift, uint32_t guest_shift,
           uint32_t offset, uint64_t write, uint64_t read, uint64_t pages) {
  auto is_writable = [=](uint32_t i) {
    const uint64_t va = uint64_t(i) << host_shift;
    const uint64_t last = va + (UINT64_C(1) << host_shift) - 1;
    if (last < offset) return false;
    const uint64_t low = (va > offset ? va - offset : 0) >> guest_shift;
    const uint64_t high = (last - offset) >> guest_shift;
    for (uint64_t j = low; j <= high; ++j) {
      if ((pages >> (j & 63)) & 1) return true;
    }
    return false;
  };
  Outcome got{write};
  uint32_t queries = 0;
  bool handled = xe::memory::TryArmUploadWatch(
      a, b, host_shift, guest_shift, offset, got.flags, read,
      [&](uint32_t i) {
        assert(i >= a && i <= b);
        ++queries;
        return is_writable(i);
      },
      [&](uint32_t i, uint32_t n) {
        assert(i >= a && i < b + 1 && n <= 1 + b - i);
        got.Protect(i, n);
      });
  ++cases;
  if (!handled) {
    assert(!queries && got == Outcome{write});
    return;
  }
  assert((a >> 6) == (b >> 6) && queries <= 1);
  ++completed;
  skipped += !queries;
  examined += queries;
  baseline += b - a + 1;
  Outcome ref{write};
  uint32_t run = 0;
  for (uint32_t i = a; i <= b; ++i) {
    const uint64_t bit = UINT64_C(1) << (i & 63);
    const bool add = is_writable(i) && !(write & bit);
    if (add) ref.flags |= bit;
    if (add && !(read & bit)) {
      ++run;
    } else if (run) {
      ref.Protect(i - run, run);
      run = 0;
    }
  }
  if (run) ref.Protect(b - run + 1, run);
  assert(ref == got && !(got.protect & read));
}
using Policy = xe::gpu::UploadWatchBatch;
using Span = Policy::Span;

void TestBatch() {
  Policy batch;
  batch.Begin(true);
  std::mt19937_64 rng(913286);
  for (unsigned n = 0; n < 150000; ++n) {
    const uint32_t base = uint32_t(rng() % 8192) * 16;
    const uint64_t live = rng();
    const uint32_t a = base + uint32_t(rng() % 16);
    const uint32_t b = std::min(base + 15, a + uint32_t(rng() % 4));
    auto mask = [](Span s) {
      return (UINT64_MAX << (s.first & 63)) & (UINT64_MAX >> (63 - (s.last & 63)));
    };
    batch.Invalidate(base, base + 15, 0, true);
    batch.Begin(true);
    for (uint32_t p = base; p <= base + 15; ++p) batch.Arm({p, p});
    batch.Invalidate(base, base + 15, live, false);
    const Span request{a, b};
    const auto span = batch.Arm(request);
    assert(span.first >= base && span.last <= base + 15);
    assert(span.first <= a && span.last >= b);
    assert(!(mask(span) & ~mask(request) & ~live));
    batch.Invalidate(base, base, 0, true);
    assert(batch.Arm(request) == request);
  }
  for (uint32_t base = 0; base < 131072; base += 16) {
    const Span whole{base, base + 15}, one{base, base};
    batch.Begin(true);
    batch.Arm(one);
    batch.Arm({base + 1, base + 15});
    batch.Invalidate(base, base + 15, UINT64_MAX, false);
    assert(batch.Arm(one) == whole);
    const Span rest{base + 1, base + 15};
    assert(batch.Arm(rest) == rest);
    batch.Invalidate(base, base + 15, 0, true);
  }
  auto stats = batch.Consume();
  assert(stats.covered >= 8192 && stats.groups >= 8192);
  assert(!batch.Consume().groups);
  batch.Begin(false);
  const Span one{0, 0}, crossing{15, 16}, invalid{131072, 131072};
  assert(batch.Arm(one) == one);
  batch.Begin(true);
  assert(batch.Arm(crossing) == crossing && batch.Arm(invalid) == invalid);
  batch.Arm({0, 15});
  batch.Invalidate(0, 15, UINT64_MAX, false);
  // A single prior upload provides no evidence of split requests.
  assert(batch.Arm(one) == one);
  batch.Arm({1, 15});
  batch.Invalidate(0, 15, UINT64_MAX, false);
  assert((batch.Arm(one) == Span{0, 15}));
  batch.Invalidate(1, 1, UINT64_MAX, false);
  assert(batch.Consume().conflicts == 1);
  batch.Begin(true);
  batch.Arm({1, 15});
  batch.Invalidate(0, 15, UINT64_MAX, false);
  assert(batch.Arm(one) == one);
  batch.Begin(false);
}

struct CounterClock {
  using time_point = std::chrono::nanoseconds;
  static inline unsigned reads = 0;
  static time_point now() { return time_point(10 * ++reads); }
};

void TestUploadTiming() {
  using Timer = xe::gpu::UploadTiming<CounterClock>;
  Timer timer;
  timer.Start();
  timer.Mark(Timer::kFind);
  timer.Finish(true, true, 4);
  assert(!CounterClock::reads && !timer.Consume().geometry);
  timer.Enable(true);
  for (int n = 0; n < 64000; ++n) {
    timer.Start();
    timer.Mark(Timer::kLock);
    if (n & 1) {
      timer.Cancel();
      continue;
    }
    timer.Mark(Timer::kFind);
    for (int split = 0; split < 2; ++split) {
      timer.Mark(Timer::kSetup);
      timer.Mark(Timer::kWatch);
      timer.Mark(Timer::kCopy);
      timer.Mark(Timer::kRecord);
    }
    timer.Finish(!(n & 2), true, 3);
  }
  const auto t = timer.Consume();
  assert(t.geometry == 16000 && t.geometry_pages == 48000);
  assert(t.sampled > 350 && t.sampled < 650);
  assert(t.sampled == t.sampled_geometry && t.sampled_pages == 3 * t.sampled);
  assert(t.ns[Timer::kLock] == 10 * t.sampled);
  assert(t.ns[Timer::kFind] == 10 * t.sampled);
  assert(t.ns[Timer::kSetup] == 20 * t.sampled);
  assert(t.ns[Timer::kWatch] == 20 * t.sampled);
  assert(t.ns[Timer::kCopy] == 20 * t.sampled);
  assert(t.ns[Timer::kRecord] == 30 * t.sampled);
  assert(!timer.Consume().sampled);
  std::printf("PASS upload watches in 8192 sectors, 150000 masks, 64000 timing trials\n");
}
}  // namespace

int main() {
  TestBatch();
  TestUploadTiming();
  for (uint32_t a = 0; a < 64; ++a) {
    for (uint32_t b = a; b < 64; ++b) {
      for (uint64_t mask : std::array<uint64_t, 5>{
               0, 1, UINT64_C(0xAAAAAAAAAAAAAAAA), UINT64_C(1) << 63,
               UINT64_MAX}) {
        Check(a, b, 12, 24, 0, mask, 0, UINT64_MAX);
        Check(a, b, 12, 24, 0, 0, mask, UINT64_MAX);
        Check(a, b, 12, 12, 0, UINT64_MAX, mask, 0);
        Check(a, b, 12, 16, 4096, mask, ~mask, UINT64_MAX);
        Check(a, b, 14, 12, 2048, mask, 0, mask);
        Check(a, b + 64, 12, 24, 0, mask, 0, 0);
      }
    }
  }
  std::mt19937_64 rng(26017);
  constexpr uint32_t shifts[] = {12, 14, 16, 24};
  for (unsigned j = 0; j < 800000; ++j) {
    const uint32_t a = uint32_t(rng() % 131008);
    const uint32_t b = a + uint32_t(rng() % ((j & 1) ? 8 : 64));
    const unsigned host = shifts[rng() % 2];
    const unsigned guest = shifts[rng() % 4];
    const unsigned offset = (j % 7) == 1 ? 2048 : (j & 1 ? 4096 : 0);
    const auto writes = (j & 3) ? rng() : UINT64_MAX;
    const auto reads = rng(), pages = rng();
    Check(a, b, host, guest, offset, writes, reads, pages);
  }
  assert(completed > 100000 && examined < baseline && skipped > 0);
  std::printf("PASS %llu watch ranges, %llu fast, %llu fully watched, "
              "%llu/%llu access lookups, identical protection calls\n",
              (unsigned long long)cases, (unsigned long long)completed,
              (unsigned long long)skipped, (unsigned long long)examined,
              (unsigned long long)baseline);
}
