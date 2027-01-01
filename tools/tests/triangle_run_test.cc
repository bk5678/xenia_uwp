// Standalone C++20 regression test, link with register_file.cc.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "xenia/gpu/d3d12/triangle_run.h"
#include "xenia/gpu/draw_scissor_extent.h"

namespace {
using namespace xe::gpu;
using namespace xe::gpu::d3d12;
struct TextureInputs {
  uint8_t signs[32];
  uint32_t scales[32];
  uint32_t scaled;
  auto GetActiveTextureSwizzledSigns(uint32_t i) const { return signs[i]; }
  auto GetActiveIntegerScaleBits(uint32_t i) const { return scales[i]; }
  bool IsActiveTextureResolutionScaled(uint32_t i) const {
    return (scaled & (1u << i)) != 0;
  }
};
struct TextureValues {
  uint32_t texture_swizzled_signs[8];
  uint32_t texture_integer_scale_bits[32];
  uint32_t textures_resolution_scaled;
  bool operator==(const TextureValues&) const = default;
};
void CheckRebinding() {
  std::mt19937 rng(711967);
  TextureInputs src{};
  TextureValues data{};
  for (uint32_t n = 0; n != 100000; ++n) {
    uint32_t mask = n % 13 ? uint32_t(rng()) : (n % 2 ? UINT32_MAX : 0);
    src.scaled = uint32_t(rng());
    auto expected = data;
    expected.textures_resolution_scaled = src.scaled & mask;
    for (uint32_t i = 0; i != 32; ++i) {
      src.signs[i] = uint8_t(rng());
      src.scales[i] = uint32_t(rng());
      if (!(mask & (1u << i))) continue;
      expected.texture_integer_scale_bits[i] = src.scales[i];
      const auto shift = i % 4 * 8;
      auto& word = expected.texture_swizzled_signs[i / 4];
      word &= ~(255u << shift);
      word |= uint32_t(src.signs[i]) << shift;
    }
    bool changed = expected != data;
    assert(UpdateTextureConstants(src, mask, data) == changed);
    assert(data == expected);
    assert(!UpdateTextureConstants(src, mask, data));
  }
  for (uint32_t skip = 1; skip < 384; ++skip) {
    TriangleRunBudget sparse;
    for (int n = 0; n < 64; ++n) assert(sparse.Probe());
    for (uint32_t i = 0; i < skip; ++i) assert(!sparse.Probe());
    assert(sparse.ResumeAfterResident());
    assert(!sparse.ResumeAfterResident());
    for (int n = 0; n < 64; ++n) assert(sparse.Probe());
    assert(!sparse.Probe());
  }
  for (unsigned successes = 0; successes <= 64; ++successes) {
    TriangleRunBudget mixed;
    for (unsigned i = 0; i < 64; ++i) {
      assert(mixed.Probe());
      if (i < successes) ++mixed.hits;
    }
    assert(mixed.Probe() == (successes >= 12));
  }
  TriangleRunBudget budget;
  for (int i = 0; i < 64; ++i) assert(budget.Probe());
  for (int i = 0; i < 384; ++i) assert(!budget.Probe());
  for (int i = 0; i < 1024; ++i) {
    assert(budget.Probe());
    if (i & 1) ++budget.hits;
  }
}
void CheckInputs() {
  RegisterFile file;
  for (auto& word : file.values) word = 0;
  std::mt19937 rng(32198765);
  for (auto r : DrawPipelineInputs::kRegisters) file[r] = uint32_t(rng());
  for (auto r : TriangleRasterInputs::kRegisters) file[r] = uint32_t(rng());
  file[XE_GPU_REG_PA_CL_CLIP_CNTL] = 0;
  auto pipeline = DrawPipelineInputs::Capture(
      file, nullptr, nullptr, 0, 0, false, false, false, false);
  auto raster = TriangleRasterInputs{1, 1, 3, 7, -1, false, false, false,
                                     TriangleRasterInputs::Capture(file)};
  auto check = [&](uint32_t r) {
    for (unsigned i = 0; i < 32; ++i) {
      file[r] ^= uint32_t(1) << i;
      assert(!MatchTriangleRegisters(file, pipeline, raster));
      file[r] ^= uint32_t(1) << i;
      assert(MatchTriangleRegisters(file, pipeline, raster));
    }
  };
  for (auto r : DrawPipelineInputs::kRegisters) check(r);
  for (auto r : TriangleRasterInputs::kRegisters) check(r);
  // Check gaps as well as used registers, including the words immediately
  // before and after every contiguous group.
  for (uint32_t r = 0x1FFF; r < 0x2401; ++r) {
    const uint32_t old = file[r];
    file[r] ^= 0x80010001u;
    const auto direct = DrawPipelineInputs::Capture(
        file, nullptr, nullptr, 0, 0, false, false, false, false);
    assert(MatchDrawWords<DrawPipelineInputs>(file, pipeline.regs) ==
           (pipeline.regs == direct.regs));
    assert(MatchDrawWords<TriangleRasterInputs>(file, raster.words) ==
           (raster.words == TriangleRasterInputs::Capture(file)));
    file[r] = old;
  }
  for (auto r : {XE_GPU_REG_VGT_DMA_BASE, XE_GPU_REG_VGT_MAX_VTX_INDX,
                 XE_GPU_REG_VGT_MIN_VTX_INDX, XE_GPU_REG_VGT_INDX_OFFSET}) {
    file[r] = 0xFEED1234;
    assert(MatchTriangleRegisters(file, pipeline, raster));
  }
  for (int plane = 0; plane < 2; ++plane) {
    reg::PA_CL_CLIP_CNTL clip{};
    if (plane) clip.ucp_ena = 1;
    else clip.clip_disable = 1;
    file[XE_GPU_REG_PA_CL_CLIP_CNTL] = clip.value;
    pipeline = DrawPipelineInputs::Capture(
        file, nullptr, nullptr, 0, 0, false, false, false, false);
    assert(!MatchTriangleRegisters(file, pipeline, raster));
    assert(MatchTriangleRegisters(file, pipeline, raster, true) == !plane);
  }
}
void CheckScissorExtent() {
  RegisterFile file;
  std::mt19937 rng(870137);
  for (uint32_t i = 0; i < 200000; ++i) {
    const int wx = int(rng() % 16384), wy = int(rng() % 16384);
    const int sx = int(rng() % 32768) - 16384;
    const int sy = int(rng() % 32768) - 16384;
    const int dx = int(rng() % 32768) - 16384;
    const int dy = int(rng() % 32768) - 16384;
    auto pack = [](int x, int y) {
      return (uint32_t(x) & 32767) | ((uint32_t(y) & 32767) << 16);
    };
    file[XE_GPU_REG_PA_SC_WINDOW_OFFSET] = pack(dx, dy);
    file[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR] = pack(sx, sy);
    file[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR] = pack(wx, wy);
    file[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL] = (i & 1) << 31;
    const int right = std::min(sx, wx + ((i & 1) ? 0 : dx));
    const int bottom = std::min(sy, wy + ((i & 1) ? 0 : dy));
    const uint32_t y = uint32_t(std::max(bottom, 0));
    assert(SameScissorExtent(file, y, false) ==
           (right < 8192 || bottom < 8192));
    assert(!SameScissorExtent(file, y + 1, false));
    assert(!SameScissorExtent(file, y, true));
  }
  file[XE_GPU_REG_PA_SC_WINDOW_OFFSET] = 0;
  file[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR] = 0x20002000;
  file[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR] = 0x20002000;
  assert(!SameScissorExtent(file, 8192, false));
  file[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR] = 0x20001FFF;
  assert(SameScissorExtent(file, 8192, false));
}
void CheckRanges() {
  RegisterFile regs;
  std::mt19937 rng(8173245);
  unsigned hits = 0;
  for (uint32_t count : {0u, 1u, 2u, 3u, 4u, 5u, UINT32_MAX}) {
    VertexFetchSlots bad{};
    bad.count = count;
    uint32_t a[4]{}, b[4]{};
    regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0] = 3;
    if (count && count <= 4) bad.slot[count - 1] = 96;
    assert(!bad.Read(regs, true, a, b));
  }
  for (uint32_t trial = 0; trial < 250000; ++trial) {
    uint32_t bitmap[3]{};
    uint32_t fetch_count = trial % 7;
    const bool allow_invalid = (trial & 1) != 0;
    for (uint32_t n = 0; n < fetch_count; ++n) {
      uint32_t i = uint32_t(rng()) % 96;
      bitmap[i >> 5] |= 1u << (i & 31);
      const uint32_t base = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + i * 2;
      regs[base] = trial % 3 ? uint32_t(rng()) | 3u : uint32_t(rng());
      regs[base + 1] = uint32_t(rng());
    }
    DirectTriangleIndex index{uint32_t(rng()) & 0x1FFDFFFEu,
                              (uint32_t(rng()) % 65535u) + 1u,
                              xenos::Endian::kNone};
    if (!(trial % 5)) index.start = 0x20000000u - 2 * index.count;
    TriangleRunRanges out{};
    const auto plan = VertexFetchSlots::Build(bitmap);
    auto compare = [&](bool allow) {
      TriangleRunRanges cached;
      const bool got = out.Collect(regs, bitmap, index, allow);
      assert(got == cached.CollectPlanned(regs, plan, index, allow));
      if (got) {
        assert(out.count == cached.count && out.count == plan.count + 1);
        for (uint32_t i = 0; i < out.count; ++i) {
          assert(out.addresses[i] == cached.addresses[i]);
          assert(out.lengths[i] == cached.lengths[i]);
        }
      }
      return got;
    };
    const bool got = compare(allow_invalid);
    unsigned expected_count = 1;
    bool valid = true;
    for (unsigned f = 0; f < 96; ++f) {
      if (!(bitmap[f / 32] & (1u << (f % 32)))) continue;
      const auto v = regs.GetVertexFetch(f);
      if (v.type != xenos::FetchConstantType::kVertex &&
          !(allow_invalid && v.type == xenos::FetchConstantType::kInvalidVertex))
        valid = false;
      if (got) {
        assert(expected_count < TriangleRunRanges::kMax);
        assert(out.addresses[expected_count] == v.address);
        assert(out.lengths[expected_count] == v.size);
      }
      ++expected_count;
    }
    assert(got == (valid && expected_count >= 2 && expected_count <= 5));
    if (plan.count) {
      // The shader has not changed. Replace the live address and size,
      // toggle its type and confirm that old contents never get reused.
      const auto base = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 +
                        2 * plan.slot[trial % plan.count];
      auto a = regs[base], b = regs[base + 1];
      regs[base] = ~a | 3u;
      regs[base + 1] = ~b;
      compare(false);
      regs[base] ^= 2u;
      compare(true);
      assert(!compare(false));
      regs[base] ^= 1u;
      assert(!compare(true));
      regs[base] = a;
      regs[base + 1] = b;
      assert(compare(allow_invalid) == got);
    }
    if (!got) continue;
    ++hits;
    assert(out.count == expected_count);
    for (uint32_t shift : {12u, 14u, 16u}) {
      assert((out.addresses[0] * 4 >> shift) == (index.start >> shift));
      assert((((out.addresses[0] + out.lengths[0]) * 4 - 1) >> shift) ==
             ((index.start + index.count * 2 - 1) >> shift));
    }
  }
  assert(hits > 85000);
  std::printf("PASS 46 registers, 250000 gather and DMA page sets, %u hits\n",
              hits);
}
// Measure the old and new gather with the same registers and index data.
// Keep shader analysis outside the timed loop and include all output words.
struct TestLayout {
  uint32_t bitmap[3]{};
  VertexFetchSlots slots{};
};
template <bool Planned>
XE_NOINLINE bool Gather(TriangleRunRanges& ranges, const RegisterFile& regs,
                        const TestLayout& layout, const DirectTriangleIndex& index) {
  if constexpr (Planned) {
    return ranges.CollectPlanned(regs, layout.slots, index, false);
  }
  return ranges.Collect(regs, layout.bitmap, index, false);
}
template <bool Planned>
XE_NOINLINE uint64_t Sweep(const RegisterFile& regs,
                           const std::array<TestLayout, 256>& layouts) {
  uint64_t result = 0;
  TriangleRunRanges ranges;
  for (unsigned i = 0; i < 131072; ++i) {
    DirectTriangleIndex index{2 * i, (i & 4095) + 1, xenos::Endian::kNone};
    if (!Gather<Planned>(ranges, regs, layouts[i & 255], index)) std::abort();
    for (unsigned j = 0; j < ranges.count; ++j) {
      result += ranges.addresses[j] ^ ranges.lengths[j];
    }
  }
  return result;
}
void TimeGather() {
  RegisterFile regs;
  std::mt19937 rng(670);
  for (uint32_t i = 0; i != 96; ++i) {
    uint32_t base = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 2 * i;
    regs[base] = uint32_t(rng()) | 3u;
    regs[base + 1] = uint32_t(rng());
  }
  for (uint32_t kind = 0; kind < 3; ++kind) {
    for (uint32_t count = 1; count <= 4; ++count) {
      std::array<TestLayout, 256> layouts{};
      for (auto& l : layouts) {
        for (uint32_t j = 0; j < count; ++j) {
          unsigned slot = kind == 0 ? j : kind == 1 ? 95 - j
                                                    : (rng() % 24) + j * 24;
          l.bitmap[slot / 32] |= 1u << (slot % 32);
        }
        l.slots = VertexFetchSlots::Build(l.bitmap);
        assert(l.slots.count == count);
      }
      auto expected = Sweep<false>(regs, layouts);
      assert(Sweep<true>(regs, layouts) == expected);
      double times[2][13];
      for (unsigned trial = 0; trial < 13; ++trial) {
        for (unsigned side = 0; side < 2; ++side) {
          unsigned which = side ^ (trial & 1);
          using Clock = std::chrono::steady_clock;
          auto begin = Clock::now();
          uint64_t value = which ? Sweep<true>(regs, layouts)
                                 : Sweep<false>(regs, layouts);
          auto end = Clock::now();
          if (value != expected) std::abort();
          times[which][trial] = std::chrono::duration<double, std::nano>(
              end - begin).count() / 131072.0;
        }
      }
      for (auto& samples : times) std::sort(samples, samples + 13);
      std::printf("FETCH_CASE %u %u %.5f %.5f\n", kind, count,
                  times[0][6], times[1][6]);
    }
  }
}
}  // namespace

int main() {
  for (uint32_t pos = 0; pos < 4096; pos += 4) {
    for (uint32_t next = 0; next < 1030; ++next) {
      assert(CanJoinQueuedPrimary(pos, 4096, next, 1024, 8192) ==
             (next < 1024 && next * 4 != pos));
    }
    assert(!CanJoinQueuedPrimary(pos, 4096, 0xBAADF00D, 16, 8192));
    assert(!CanJoinQueuedPrimary(pos + 1, 4096, 0, 16, 8192));
    assert(!CanJoinQueuedPrimary(pos, 4096, 0, 1025, 8192));
    assert(!CanJoinQueuedPrimary(pos, 4096, 0, 0, 8192));
  }
  CheckRebinding();
  CheckInputs();
  CheckScissorExtent();
  CheckRanges();
  TimeGather();
}
