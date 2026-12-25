// Standalone C++20 regression test, link with register_file.cc.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

#include "xenia/gpu/d3d12/triangle_run.h"

namespace {
using namespace xe::gpu;
using namespace xe::gpu::d3d12;
void CheckInputs() {
  RegisterFile file;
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
  }
}
void CheckRanges() {
  RegisterFile regs;
  std::mt19937 rng(8173245);
  unsigned hits = 0;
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
    const bool got = out.Collect(regs, bitmap, index, allow_invalid);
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
  CheckInputs();
  CheckRanges();
}
