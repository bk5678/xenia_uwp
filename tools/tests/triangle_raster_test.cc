// C++20 standalone regression test with src/xenia/gpu/register_file.cc.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

#include "xenia/gpu/d3d12/draw_pipeline_inputs.h"
#include "xenia/gpu/d3d12/triangle_raster.h"

namespace {
using namespace xe::gpu;
using namespace xe::gpu::d3d12;
struct Constants {
  xenos::Endian vertex_index_endian;
  uint32_t vertex_index_offset;
  uint32_t vertex_index_min;
  uint32_t vertex_index_max;
  bool operator==(const Constants&) const = default;
};
void TestRaster() {
  RegisterFile file;
  auto raster = [&] {
    return TriangleRasterInputs{1, 1, 3, 7, -1, false, true, false,
                                TriangleRasterInputs::Capture(file)};
  };
  auto initial = raster();
  for (auto index : TriangleRasterInputs::kRegisters) {
    for (uint32_t bit = 0; bit < 32; ++bit) {
      file[index] ^= (uint32_t(1) << bit);
      assert(raster() != initial);
      file[index] ^= (uint32_t(1) << bit);
      assert(raster() == initial);
    }
  }
  auto different = initial;
  ++different.scale_x;
  assert(different != initial);
  different = initial;
  ++different.scale_y;
  assert(different != initial);
  different = initial;
  different.used_textures ^= 8;
  assert(different != initial);
  different = initial;
  different.targets ^= 4;
  assert(different != initial);
  different = initial;
  ++different.anisotropy;
  assert(different != initial);
  different = initial;
  different.gamma_as_unorm = !initial.gamma_as_unorm;
  assert(different != initial);
  different = initial;
  different.truncate_fixed = !initial.truncate_fixed;
  assert(different != initial);
  different = initial;
  different.volume_as_2d = !initial.volume_as_2d;
  assert(different != initial);
}
void TestIndices() {
  RegisterFile file;
  std::mt19937 rng(224891);
  Constants previous{};
  size_t hits = 0;
  constexpr uint32_t size = 512u << 20;
  for (size_t i = 0; i < 300000; ++i) {
    reg::VGT_DRAW_INITIATOR draw;
    reg::VGT_DMA_SIZE dma;
    reg::VGT_OUTPUT_PATH_CNTL path;
    draw.value = uint32_t(rng());
    dma.value = uint32_t(rng());
    path.value = uint32_t(rng());
    if (i % 2) {
      draw.prim_type = xenos::PrimitiveType::kTriangleList;
      draw.source_select = xenos::SourceSelect::kDMA;
      draw.index_size = xenos::IndexFormat::kInt16;
    }
    if (i % 3 == 0) dma.num_words = draw.num_indices;
    if (i % 5 == 0) dma.num_words = draw.num_indices ? draw.num_indices - 1 : 0;
    if (i % 7 == 0) draw.num_indices = 0;
    uint32_t start = uint32_t(rng()) & (size - 1);
    if (i % 11 == 0) start = UINT32_MAX;
    if (i % 13 == 0) start = size - draw.num_indices * 2u + uint32_t(i % 4);
    file[XE_GPU_REG_VGT_DRAW_INITIATOR] = draw.value;
    file[XE_GPU_REG_VGT_OUTPUT_PATH_CNTL] = path.value;
    file[XE_GPU_REG_VGT_DMA_SIZE] = dma.value;
    file[XE_GPU_REG_VGT_DMA_BASE] = start;
    const bool reference =
        draw.prim_type == xenos::PrimitiveType::kTriangleList &&
        draw.source_select == xenos::SourceSelect::kDMA &&
        draw.index_size == xenos::IndexFormat::kInt16 &&
        draw.num_indices && draw.num_indices <= dma.num_words &&
        (dma.swap_mode == xenos::Endian::kNone ||
         dma.swap_mode == xenos::Endian::k8in16) &&
        (draw.major_mode == xenos::MajorMode::kImplicit ||
         path.path_select != xenos::VGTOutputPath::kTessellationEnable) &&
        uint64_t(start / 2) * 2 + uint64_t(draw.num_indices) * 2 <= size;
    DirectTriangleIndex out{};
    assert(DirectTriangleIndex::Try(file, size, out) == reference);
    if (reference) {
      assert(out.start == start - start % 2 && out.count == draw.num_indices);
      assert(out.endian == dma.swap_mode);
      ++hits;
    }
    file[XE_GPU_REG_VGT_INDX_OFFSET] = uint32_t(rng());
    file[XE_GPU_REG_VGT_MIN_VTX_INDX] = uint32_t(rng());
    file[XE_GPU_REG_VGT_MAX_VTX_INDX] = uint32_t(rng());
    Constants expected{dma.swap_mode,
                       file.Get<reg::VGT_INDX_OFFSET>().indx_offset,
                       file.Get<reg::VGT_MIN_VTX_INDX>().min_indx,
                       file.Get<reg::VGT_MAX_VTX_INDX>().max_indx};
    bool changed = previous != expected;
    assert(UpdateTriangleIndices(file, dma.swap_mode, previous) == changed);
    assert(previous == expected);
    assert(!UpdateTriangleIndices(file, dma.swap_mode, previous));
  }
  assert(hits > 20000);
  std::printf("PASS 300000 cases, %zu direct, %zu raster words\n", hits,
              TriangleRasterInputs::kCount);
}
}  // namespace

int main() {
  TestRaster();
  TestIndices();
}
