// Standalone reference comparison for watched upload mappings.
#include "xenia/base/upload_watch.h"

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
}  // namespace

int main() {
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
