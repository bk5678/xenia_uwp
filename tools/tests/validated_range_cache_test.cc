#include "src/xenia/gpu/validated_range_cache.h"
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
using xe::gpu::ValidatedRangeCache;
int main() {
  ValidatedRangeCache c;
  assert(!c.Contains(0,0)); c.Insert(0,0); assert(c.Contains(0,0));
  c.Invalidate(1,1); assert(c.Contains(0,0));
  c.Invalidate(0,0); assert(!c.Contains(0,0));
  c.Insert(63,65); c.Invalidate(64,64); assert(!c.Contains(63,65));
  c.Insert(0,131071); c.Invalidate(131071,131071); assert(!c.Contains(0,131071));
  c.Insert(65536,131071); assert(c.Contains(65536,131071));
  c.Clear(); assert(!c.Contains(65536,131071));
  std::mt19937 rng(0x4156081c);
  std::array<bool,512> valid{};
  for (int n=0;n<300000;++n) {
    uint32_t first=rng()%512, last=std::min(511u,first+rng()%97);
    switch(rng()%8) {
      case 0: // CPU invalidation, including widened page ranges.
      case 1:
        c.Invalidate(first,last);
        std::fill(valid.begin()+first,valid.begin()+last+1,false);
        break;
      case 2: // Upload or GPU write can only add validity.
      case 3:
        std::fill(valid.begin()+first,valid.begin()+last+1,true);
        break;
      case 4: // Trace/frame reset and object lifecycle.
        c.Clear();
        for(auto& v:valid) v=(rng()%2)!=0;
        break;
      default:
        if(c.Contains(first,last))
          assert(std::all_of(valid.begin()+first,valid.begin()+last+1,[](bool b){return b;}));
        else if(std::all_of(valid.begin()+first,valid.begin()+last+1,[](bool b){return b;}))
          c.Insert(first,last);
        break;
    }
    // Independently probe stale cache hits even when no request was made.
    for(int j=0;j<3;++j) {
      uint32_t lo=rng()%512,hi=std::min(511u,lo+rng()%97);
      if(c.Contains(lo,hi)) assert(std::all_of(valid.begin()+lo,valid.begin()+hi+1,[](bool b){return b;}));
    }
  }
}
