// Standalone reference comparison for watched upload mappings.
#include "xenia/base/upload_watch.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <algorithm>
#include <chrono>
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


namespace {
struct Word {
  uint64_t notify_on_invalidation = 0;
  uint64_t notify_on_read = 0;
  bool operator==(const Word&) const = default;
};
using Table = std::array<Word, 9>;

struct Runs {
  std::array<uint32_t, 290> regions{};
  unsigned size = 0;
  void operator()(unsigned p, unsigned n) {
    assert(p < 576 && n && p + n <= 576 && size < regions.size());
    regions[size++] = (p << 16) | n;
  }
  bool operator==(const Runs&) const = default;
};

// Reference follows PhysicalHeap::EnableAccessCallbacksInner<true,false>.
// Match the published flags, every unchanged read callback, and both
// endpoints and ordering of every host protection request.
template <class Writable, class Protect>
void ArmPages(Table& words, unsigned a, unsigned b, unsigned guest_shift,
              unsigned offset, Writable writable, Protect protect) {
  unsigned open = UINT32_MAX;
  for (unsigned p = a; p <= b; ++p) {
    unsigned guest = ((p << 12) - offset) >> guest_shift;
    auto& entry = words[p >> 6];
    uint64_t bit = uint64_t(1) << (p & 63);
    bool set = false;
    if (writable(guest) && !(entry.notify_on_invalidation & bit)) {
      entry.notify_on_invalidation |= bit;
      set = !(entry.notify_on_read & bit);
    }
    if (set) {
      if (open == UINT32_MAX) open = p;
    } else if (open != UINT32_MAX) {
      protect(open,p-open);
      open = UINT32_MAX;
    }
  }
  if (open != UINT32_MAX) protect(open,b+1-open);
}

void Spans() {
  std::mt19937_64 rng(9438811);
  uint64_t total = 0, old_lookups = 0, new_lookups = 0, calls = 0;
  auto check = [&](unsigned a, unsigned b, unsigned shift, unsigned skip,
                   Table words, uint64_t permissions) {
    Table wanted = words;
    Runs left, right;
    auto writable = [=](unsigned guest) {
      return bool(permissions & (uint64_t(1) << (guest & 63)));
    };
    ArmPages(wanted,a,b,shift,skip << 12,writable,
             [&](unsigned page,unsigned n) { left(page,n); });
    unsigned prior = UINT32_MAX;
    bool ok = xe::memory::TryArmUploadSpan(
        a,b,12,shift,skip << 12,words.data(),576,[&](unsigned guest) {
          assert(guest < 576 && (prior == UINT32_MAX || prior < guest));
          prior = guest;
          ++new_lookups;
          return writable(guest);
        },[&](unsigned page,unsigned n) { right(page,n); });
    assert(ok && words == wanted && left == right);
    ++total;
    old_lookups += b - a + 1;
    calls += left.size;
  };
  // Full words, isolated end bits and contiguous runs across word edges.
  constexpr unsigned shifts[] = {12,13,14,16,18,20,24};
  for (auto s : shifts) {
    for (unsigned skip : {0u,1u,5u,63u}) {
      for (unsigned a = 63; a < 133; ++a) {
        for (unsigned n : {1u,2u,15u,63u,64u,65u,130u,350u}) {
          check(a,a+n-1,s,skip,Table{},UINT64_MAX);
          Table table{};
          table[2].notify_on_read = 1;
          table[3].notify_on_invalidation = uint64_t(1) << 63;
          check(a,a+n-1,s,skip,table,UINT64_MAX);
          check(a,a+n-1,s,skip,table,0xA4E004DFF51CE1BFULL);
        }
      }
    }
  }
  for (unsigned j = 0; j < 400000; ++j) {
    unsigned s = shifts[rng()%7];
    unsigned skip = rng()%80;
    unsigned a = skip+rng()%150;
    unsigned b = a + rng()%320;
    Table table{};
    for (auto& word : table) {
      word.notify_on_invalidation = j%7 == 0 ? UINT64_MAX : j%5 == 0 ? 0 : rng();
      word.notify_on_read = j%4 ? rng() : 0;
    }
    check(a,b,s,skip,table,j%3 ? rng() : UINT64_MAX);
  }
  auto reject = [](uint32_t a, uint32_t b, uint32_t host, uint32_t guest,
                   uint32_t offset, uint32_t pages) {
    Table table{};
    assert(!xe::memory::TryArmUploadSpan(
        a,b,host,guest,offset,table.data(),pages,
        [](unsigned) { assert(false); return true; },
        [](unsigned,unsigned) { assert(false); }));
    assert(table == Table{});
  };
  reject(7,6,12,16,0,100);
  reject(0,64,14,16,0,100);
  reject(0,64,12,10,0,100);
  reject(0,64,12,32,0,100);
  reject(1,64,12,16,17,100);
  reject(0,64,12,16,4096,100);
  reject(0,64,12,12,0,64);
  reject(7,UINT32_MAX,12,16,0,100);
  assert(new_lookups < old_lookups && calls);
  std::printf("PASS watch spans %llu cases, %llu identical protection calls, %llu/%llu lookups\n",
              (unsigned long long)total,(unsigned long long)calls,
              (unsigned long long)new_lookups,(unsigned long long)old_lookups);
}
}  // namespace


// Include the existing one-page shortcut in both measurements. Time only
// watch bookkeeping and a deterministic digest of requested ranges. No OS
// protection call, D3D copy, lock acquisition or Xbox timing is implied.
struct Work {
  uint32_t first, last, shift, offset;
  Table initial;
  std::array<uint64_t,9> writable;
};

#if defined(_MSC_VER)
#define WATCH_NOINLINE __declspec(noinline)
#else
#define WATCH_NOINLINE __attribute__((noinline))
#endif
template <bool spans>
WATCH_NOINLINE uint64_t MeasureOne(const Work& w) {
  auto& options = w.writable;
  auto table = w.initial;
  uint64_t digest = 0;
  auto change = [&](uint32_t start, uint32_t count) {
    digest = digest*0x10003u + start*128u + count;
  };
  auto query = [&](uint32_t guest) {
    return (options[guest >> 6] >> (guest & 63)) & 1;
  };
  auto& initial = table[w.first >> 6];
  if (!xe::memory::TryArmUploadWatch(
          w.first,w.last,12,w.shift,w.offset,initial.notify_on_invalidation,
          initial.notify_on_read,
          [&](uint32_t page) { return query(((page << 12) - w.offset) >> w.shift); },
          change)) {
    if (!spans || !xe::memory::UseUploadSpan(w.first,w.last) ||
        !xe::memory::TryArmUploadSpan(
            w.first,w.last,12,w.shift,w.offset,table.data(),576,query,change)) {
      ArmPages(table,w.first,w.last,w.shift,w.offset,query,change);
    }
  }
  for (uint32_t i = w.first >> 6; i <= (w.last >> 6); ++i)
    digest = digest*0x10001u + table[i].notify_on_invalidation;
  return digest;
}

void Bench() {
  std::mt19937_64 rng(79004334);
  constexpr unsigned items = 512, loops = 64, trials = 11;
  std::array<Work,items> inputs{};
  for (unsigned shift : {12u,16u,24u}) {
    for (unsigned width : {4u,16u,64u}) {
      for (unsigned flavor = 0; flavor < 4; ++flavor) {
        for (auto& item : inputs) {
          item.first = 1 + rng()%384;
          item.last = item.first + width - 1;
          item.offset = (rng() & 1) << 12;
          item.shift = shift;
          for (auto& slot : item.initial) {
            slot.notify_on_invalidation = flavor == 0 ? 0 :
                flavor == 1 ? UINT64_MAX : rng();
            slot.notify_on_read = flavor == 3 ? rng() : 0;
          }
          for (auto& slot : item.writable)
            slot = flavor == 3 ? rng() : UINT64_MAX;
          assert(MeasureOne<false>(item) == MeasureOne<true>(item));
        }
        std::array<double,trials> times[2]{};
        uint64_t digest[2] = {};
        for (int trial = -1; trial < int(trials); ++trial) {
          for (int j = 0; j < 2; ++j) {
            unsigned index = (trial + j + 1) & 1;
            auto work = index ? &MeasureOne<true> : &MeasureOne<false>;
            auto start = std::chrono::steady_clock::now();
            uint64_t result = 0;
            for (unsigned loop = 0; loop < loops; ++loop)
              for (auto& item : inputs) result += work(item);
            auto elapsed = std::chrono::steady_clock::now() - start;
            digest[index] += result;
            if (trial >= 0)
              times[index][trial] = std::chrono::duration<double,std::nano>(
                  elapsed).count() / (loops * items);
          }
          assert(digest[0] == digest[1]);
        }
        for (auto& t : times) std::sort(t.begin(),t.end());
        std::printf("watch CPU shift=%u pages=%u flavor=%u ns %.3f/%.3f\n",
                    shift,width,flavor,times[0][trials/2],times[1][trials/2]);
      }
    }
  }
}
#undef WATCH_NOINLINE

int main(int argc, char**) {
  assert(!xe::memory::UseUploadSpan(0,14));
  assert(!xe::memory::UseUploadSpan(10,9));
  assert(xe::memory::UseUploadSpan(7,22));
  Spans();
  if (argc > 1) Bench();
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
