// Released under the BSD license in LICENSE.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include "xenia/gpu/geometry_index.h"

using xe::gpu::GeometryGaps;
using xe::gpu::GeometryIndex;
constexpr uint32_t pool = GeometryGaps::kPages;

int main() {
  constexpr uint32_t bytes = GeometryIndex::kMaxPages * GeometryIndex::kPage;
  std::array<uint8_t, bytes + 32> source{}, destination{};
  std::mt19937 gen(86239);
  for (auto& v : source) v = uint8_t(gen());
  unsigned long long staged = 0, refused = 0, verified = 0;
  GeometryIndex index;
  // Include both ends of shared memory, 64-page block boundaries, partial
  // coverage, GPU-owned holes, same-page aliases and unchanged ranges.
  for (unsigned iteration = 0; iteration < 65536; ++iteration) {
    const uint32_t n = 2 + gen() % 4, pages = 1 + gen() % 7;
    const uint32_t first = iteration % 5 == 0 ? 0 :
                           iteration % 5 == 1 ? pool - pages :
                           iteration % 5 == 2 ? 63 : gen() % (pool - pages);
    const uint32_t last = first + pages - 1;
    const uint32_t intruder = gen() % pages + first;
    const uint32_t scenario = gen() % 9;
    const uint32_t universe = first ? first - 1 : last + 1;
    const uint32_t word = gen() % 500;
    uint32_t a[5] = {first * 1024 + word};
    uint32_t l[5] = {pages * 1024 - word - gen() % 500};
    for (unsigned i = 1; i < n; ++i) {
      a[i] = universe * 1024 + (gen() % 100);
      l[i] = 1 + gen() % 760;
    }
    if (scenario == 0) a[1] = intruder * 1024;
    if (scenario == 1) l[1] = 0;
    if (scenario == 2) a[1] = UINT32_MAX;
    GeometryGaps gaps;
    bool plan = gaps.Plan(
        a, l, n,
        [&](uint32_t, uint32_t) { return scenario != 3; },
        [&](uint32_t block) {
          uint64_t valid = 0;
          for (unsigned b = 0; b < 64; ++b) {
            const auto pg = b + block * 64;
            if ((pg < first || pg > last) ? scenario != 4 :
                (scenario == 5 && pg == intruder)) valid |= uint64_t(1) << b;
          }
          return valid;
        }, [&](uint32_t, uint32_t) { return scenario != 6; });
    const bool expected = pages <= 4 && scenario >= 7;
    assert((plan && GeometryIndex::Isolated(gaps, a, l, n)) == expected);
    if (!expected) { ++refused; continue; }
    ++staged;
    index.Begin(true);
    unsigned calls = 0;
    const uint32_t len = 4096 * pages;
    std::memset(destination.data(), 0xad, destination.size());
    auto allocate = [&](uint32_t bytes, uint64_t& gpu) {
      assert(!calls && bytes == len);
      ++calls;
      gpu = 0x456780000ULL;
      return destination.data() + 16;
    };
    auto protect = [&](uint32_t start, uint32_t size) {
      assert(calls == 1 && start == first * 4096 && size == len);
      ++calls;
      return source.data() + 16;
    };
    assert(!index.Stage(gaps,a,l,n,7,9,allocate,protect));
    assert(index.Stage(gaps,a,l,n,7,8,allocate,protect));
    assert(!index.Stage(gaps,a,l,n,7,8,allocate,protect));
    assert(calls == 2);
    assert(!std::memcmp(source.data()+16,destination.data()+16,len));
    for (unsigned i = 0; i < 16; ++i) {
      assert(destination[i] == 0xad && destination[16+len+i] == 0xad);
    }
    assert(index.Matches(a,l,n,7,8));
    assert(!index.Matches(a,l,n,6,8));
    assert(!index.Matches(a,l,n,7,9));
    assert(!index.Matches(a,l,n,7,10));
    assert(!index.Matches(a,l,n-1,7,8));
    ++a[n-1];
    assert(!index.Matches(a,l,n,7,8));
    --a[n-1];
    ++l[n-1];
    assert(!index.Matches(a,l,n,7,8));
    --l[n-1];
    a[0]=first*1024;
    l[0]=1;
    assert(index.Matches(a,l,n,7,8));
    a[0]=last*1024 + 1023;
    assert(index.Matches(a,l,n,7,8));
    ++l[0];
    assert(!index.Matches(a,l,n,7,8));
    const uint32_t start = first * 4096;
    assert(index.Contains(start,len / 2));
    assert(!index.Contains(start - 2,1));
    assert(!index.Contains(start + 1,1));
    assert(!index.Contains(start,0));
    assert(!index.Contains(start,UINT32_MAX));
    assert(!index.Contains(start+len,1));
    assert(!index.Contains(start+len-2,2));
    for (unsigned p : {0u,2u,len-6,len-4,len-2}) {
      for (bool success : {false,true}) {
        unsigned step=0;
        auto bind=[&](uint64_t addr, uint32_t extent) {
          if (!step) assert(addr==0x456780000ULL && extent==len);
          else assert(step==2 && addr==0x10000 && extent==4096*pool);
          ++step;
        };
        uint32_t count=(len-p)/2;
        assert(index.Draw(0x10000,4096*pool,start+p,count,bind,[&](uint32_t local) {
          assert(step==1 && local==p);
          ++step;
          return success;
        })==success);
        assert(step==3);
        ++verified;
      }
    }
    index.Begin(false);
    assert(!index.Matches(a,l,n,7,8) && !index.Contains(start,1));
    assert(!index.Stage(gaps,a,l,n,7,8,allocate,protect));
  }
  GeometryGaps gap;
  gap.spans[0] = {1,1};
  gap.count = gap.pages = 1;
  uint32_t offsets[2] = {1024,0}, sizes[2]={2,20};
  auto reserve = [&](uint32_t, uint64_t& gpu) { gpu=0x10000; return destination.data(); };
  auto read = [&](uint32_t, uint32_t) { return source.data(); };
  index.Begin(true);
  assert(!index.Stage(gap,offsets,sizes,2,1,2,
      [](uint32_t,uint64_t&)->uint8_t*{return nullptr;},read));
  assert(!index.Stage(gap,offsets,sizes,2,1,2,reserve,
      [](uint32_t,uint32_t)->uint8_t*{return nullptr;}));
  for (uint32_t i=0; i<=GeometryIndex::kFramePages; ++i) {
    offsets[0] = (i+1)*1024;
    gap.spans[0].first=i+1;
    assert(index.Stage(gap,offsets,sizes,2,1,2,reserve,read)==
           (i<GeometryIndex::kFramePages));
  }
  assert(refused + staged == 65536 && staged > 7000);
  std::printf("PASS geometry index staged=%llu refused=%llu ordered=%llu budget=%u\n",
              staged,refused,verified,GeometryIndex::kFramePages);
}
