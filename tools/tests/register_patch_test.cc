// Differential checks for PM4 shader and side-effect-free context writes.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>

#include "xenia/gpu/d3d12/draw_upload_plan.h"
#include "xenia/gpu/d3d12/frame_edges.h"
#include "xenia/gpu/d3d12/register_patch.h"
#include "xenia/gpu/d3d12/stream_context.h"
#include "xenia/gpu/d3d12/triangle_run.h"

using namespace xe::gpu;
using namespace xe::gpu::d3d12;
using History = StreamContext<DrawPipelineInputs, TriangleRasterInputs>;

static void Store(uint8_t* data, uint32_t word) {
  data[0] = uint8_t(word >> 24);
  data[1] = uint8_t(word >> 16);
  data[2] = uint8_t(word >> 8);
  data[3] = uint8_t(word);
}

static void TestEdges() {
  EdgeWindow<120> x;
  x.current.Clip(0, 1280, 720, 0, 1200);
  x.Record(0);
  x.current.Clip(0, 1280, 720, 0, 1280);
  x.current.Copy(1280, 1280, 720);
  x.Record(1);
  for (const auto width : {896u, 928u, 1024u, 1280u, 1920u}) {
    x.current.Clip(0, float(width), 512, 0, int(width - width / 16));
    assert(x.current.flags == 1);
    x.current.Copy(width, width - width / 16, 512);
    assert(x.current.flags == 3);
    x.Record(2);
  }
  for (uint32_t w : {16u, 32u, 64u}) {
    for (uint32_t pitch = w; pitch <= 80; ++pitch) {
      for (uint32_t split = 1; split < w; ++split) {
        FrameEdges::Tiles joined(w, pitch);
        joined.Add(pitch * 5 + split, w - split, 8);
        joined.Add(pitch * 5, split, 8);
        assert(joined.inside_rows == 8 && joined.edge_rows == 8);
        x.current.Count(joined);
        assert(x.current.flags == 8);
        x.Record(3);
        joined.Add(0, w - w / 16, 5);
        x.current.Count(joined);
        assert(x.current.flags == 12);
        x.Record(4);
      }
    }
  }
  assert(x.Mask().substr(0, 4) == "038c");
  for (unsigned i = 1; i <= 120; ++i) x.Record(i);
  assert(x.Mask() == std::string(120, '0'));
}

int main() {
  TestEdges();
  std::mt19937 gen(0x4184);
  uint64_t cases = 0;
  for (uint32_t n = 1; n <= RegisterPatch::kMaximum; ++n) {
    for (uint32_t skew = 0; skew < 16; ++skew) {
      // Exact end of allocations even at odd payload and bank alignments.
      auto payload = std::make_unique<uint8_t[]>(4 * n + skew);
      auto words = std::make_unique<uint32_t[]>(n + (skew & 3));
      auto* src = payload.get() + skew;
      auto* dst = words.get() + (skew & 3);
      for (unsigned i = 0; i < n; ++i) {
        dst[i] = gen();
        Store(src + 4 * i, dst[i]);
      }
      assert(!RegisterPatch::Apply(dst, src, n).count);
      for (uint32_t a = 0; a < n; ++a) {
        for (uint32_t b = a; b < n; ++b) {
          Store(src + 4 * a, dst[a] ^ 0x80000000u);
          Store(src + 4 * b, dst[b] ^ 0x00000001u);
          const auto part = RegisterPatch::Apply(dst, src, n);
          assert(part.first == a && part.count == b - a + 1);
          assert(!RegisterPatch::Apply(dst, src, n).count);
          ++cases;
        }
      }
    }
  }
  std::array<uint32_t, 2048> live{}, expected{};
  for (unsigned loop = 0; loop < 600000; ++loop) {
    const auto n = 1u + uint32_t(gen() % 32);
    const auto p = uint32_t(gen() % (live.size() + 1 - n));
    const auto offset = uint32_t(gen() & 15);
    uint8_t bytes[144]{};
    uint32_t mask = loop % 6 ? gen() : 0;
    for (uint32_t j = 0; j < n; ++j) {
      if (mask & (1u << j)) expected[p + j] ^= (gen() | 1u);
      Store(bytes + offset + 4 * j, expected[p + j]);
    }
    if (n < 32) mask &= (1u << n) - 1;
    const auto part = RegisterPatch::Apply(live.data() + p, bytes + offset, n);
    assert(live == expected);
    uint64_t bank[4]{gen(), gen(), gen(), gen()};
    History h;
    h.Establish();
    const auto reg = p + History::kStart;
    if (part.count && h.Watching(reg, n)) {
      h.Write(reg + part.first, part.count);
    }
    const bool kept = h.Take();
    const uint32_t fetch = gen() % (193u - n);
    const uint32_t lines = !part.count ? FetchCoverage::kAll :
        FetchCoverage::AfterWrite(FetchCoverage::kAll, fetch + part.first, part.count);
    const auto start = (fetch + part.first) / 6;
    const auto end = (fetch + part.first + part.count - 1) / 6;
    if (!mask) assert(!part.count && kept && lines == FetchCoverage::kAll);
    for (uint32_t bits = mask; bits; bits &= bits - 1) {
      const auto bit = uint32_t(std::countr_zero(bits));
      assert(bit >= part.first && bit < part.first + part.count);
      assert(!kept || !History::Relevant(reg + bit, 1));
      assert(!(lines & (1u << ((fetch + bit) / 16))));
      assert(start <= (fetch + bit) / 6 && (fetch + bit) / 6 <= end);
      for (const auto base : {0u, 256u}) {
        if (TouchesFloatBank(bank, base, p + bit, 1)) {
          assert(TouchesFloatBank(bank, base, p + part.first, part.count));
        }
      }
    }
    ++cases;
  }
  assert(!RegisterPatch::Apply(nullptr, nullptr, 0).count);
  assert(!RegisterPatch::Apply(nullptr, nullptr, 33).count);
  printf("PASS %llu full and partial ALU, context and fetch updates\n",
         static_cast<unsigned long long>(cases));
}
