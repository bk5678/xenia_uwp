// Standalone test. Compile as C++20 with src/xenia/gpu/register_file.cc,
// include paths . and src, and assertions enabled.
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

#include "xenia/gpu/d3d12/draw_pipeline_inputs.h"
#include "xenia/gpu/d3d12/sampler_parameter_memo.h"
#include "xenia/gpu/shared_page_validity.h"

namespace {
using namespace xe::gpu;
using namespace xe::gpu::d3d12;

void CheckPipeline() {
  RegisterFile regs;
  int vs = 0, ps = 1, other = 2, pipeline = 3;
  auto capture = [&] {
    return DrawPipelineInputs::Capture(regs, &vs, &ps, 7, 15, false, true,
                                       true, false);
  };
  DrawPipelineMemo memo;
  auto initial = capture();
  assert(!memo.Take(&pipeline, initial, true));
  for (uint32_t index : DrawPipelineInputs::kRegisters) {
    for (unsigned bit = 0; bit < 32; ++bit) {
      regs[index] ^= uint32_t(1) << bit;
      memo.Remember(initial, &pipeline, 3);
      assert(!memo.Take(&pipeline, capture(), true));
      regs[index] ^= uint32_t(1) << bit;
    }
  }
  for (int i = 0; i < 8; ++i) {
    auto changed = initial;
    if (i == 0) changed.vertex = &other;
    if (i == 1) changed.pixel = nullptr;
    if (i == 2) changed.mask ^= 1;
    if (i == 3) changed.depth ^= 1;
    if (i >= 4) changed.flags ^= uint32_t(1) << (i - 4);
    memo.Remember(initial, &pipeline, 3);
    assert(!memo.Take(&pipeline, changed, true));
  }
  memo.Remember(initial, &pipeline, 3);
  assert(!memo.Take(&other, initial, true));
  memo.Remember(initial, &pipeline, 3);
  assert(!memo.Take(&pipeline, initial, false));
  assert(!memo.Take(&pipeline, initial, true));
  memo.Remember(initial, &pipeline, 3);
  memo.Reset();
  assert(!memo.Take(&pipeline, initial, true));
  memo.Remember(initial, &pipeline, 3);
  regs[XE_GPU_REG_VGT_DMA_BASE] += 64;
  regs[XE_GPU_REG_SHADER_CONSTANT_000_X] ^= 42;
  regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0] += 9;
  assert(memo.Take(&pipeline, capture(), true));
  assert(memo.bound_targets == 3);
}

void CheckSamplers() {
  struct Binding {
    xenos::TextureFilter mag_filter, min_filter, mip_filter;
    xenos::AnisoFilter aniso_filter;
  };
  Binding binding{};
  SamplerParameterMemo memo;
  xenos::xe_gpu_texture_fetch_t fetch{};
  uint32_t result = 0;
  auto original = SamplerParameterMemo::Capture(fetch, binding, -1);
  for (unsigned s = 0; s < 32; ++s) {
    assert(!memo.Lookup(s, original, result));
    memo.Remember(s, original, 1000 + s);
    for (unsigned i = 0; i < 192; ++i) {
      std::array<uint32_t, 6> bits{};
      bits[i / 32] = uint32_t(1) << (i & 31);
      std::memcpy(&fetch, bits.data(), sizeof(fetch));
      assert(!memo.Lookup(
          s, SamplerParameterMemo::Capture(fetch, binding, -1), result));
    }
    std::memset(&fetch, 0, sizeof(fetch));
    for (unsigned i = 0; i < 5; ++i) {
      Binding edited{};
      if (i == 0) edited.mag_filter = xenos::TextureFilter(1);
      if (i == 1) edited.min_filter = xenos::TextureFilter(1);
      if (i == 2) edited.mip_filter = xenos::TextureFilter(1);
      if (i == 3) edited.aniso_filter = xenos::AnisoFilter(1);
      assert(!memo.Lookup(s, SamplerParameterMemo::Capture(
                                 fetch, edited, i == 4 ? 0 : -1),
                          result));
    }
  }
  for (unsigned s = 0; s < 32; ++s) {
    assert(memo.Lookup(s, original, result) && result == 1000 + s);
  }
}

void CheckPages() {
  std::mt19937_64 random(23971);
  std::array<uint64_t, 2048> page_map{};
  for (unsigned n = 0; n < 150000; ++n) {
    unsigned block = unsigned(random() % page_map.size());
    uint64_t value = (n % 3) ? random() : UINT64_MAX;
    SharedPageValidity::StoreLocked(page_map[block], value);
    uint32_t first = uint32_t(random() & 63);
    uint32_t last = first + uint32_t(random() % (64 - first));
    bool expected = true;
    for (unsigned j = first; j <= last; ++j) {
      expected &= (value & (uint64_t(1) << j)) != 0;
    }
    assert(SharedPageValidity::Covers(page_map.data(), 64 * block + first,
                                      64 * block + last) == expected);
    assert(!SharedPageValidity::Covers(page_map.data(), 64 * block + first,
                                       64 * block + 64));
  }
  // Concurrent snapshots must never invent a word with both halves valid.
  uint64_t shared = 0;
  std::atomic<bool> start{false};
  std::thread worker([&] {
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (unsigned i = 0; i < 100000; ++i) {
      SharedPageValidity::StoreLocked(
          shared, i & 1 ? UINT64_C(0xffffffff) : UINT64_C(0xffffffff00000000));
    }
  });
  start.store(true, std::memory_order_release);
  for (unsigned i = 0; i < 100000; ++i) {
    assert(!SharedPageValidity::Covers(&shared, 31, 32));
  }
  worker.join();
}
}  // namespace

int main() {
  CheckPipeline();
  CheckSamplers();
  CheckPages();
  std::puts("PASS pipeline state, sampler inputs, 150000 page masks and concurrent invalidations");
}
