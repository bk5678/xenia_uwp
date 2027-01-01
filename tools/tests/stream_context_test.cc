/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

#include "xenia/base/frame_activity.h"
#include "xenia/gpu/d3d12/draw_fetch_plan.h"
#include "xenia/gpu/d3d12/guest_swap_window.h"
#include "xenia/gpu/d3d12/stream_context.h"
#include "xenia/gpu/d3d12/triangle_run.h"

using namespace xe::gpu;
using namespace xe::gpu::d3d12;
using History = StreamContext<DrawPipelineInputs, TriangleRasterInputs>;
static_assert(!History::Relevant(XE_GPU_REG_VGT_DRAW_INITIATOR, 1));
static_assert(!History::Relevant(XE_GPU_REG_VGT_EVENT_INITIATOR, 1));
static_assert(!History::Relevant(XE_GPU_REG_VGT_DMA_BASE, 1));
static_assert(!History::Relevant(XE_GPU_REG_VGT_DMA_SIZE, 1));
static_assert(History::Relevant(XE_GPU_REG_PA_CL_CLIP_CNTL, 1));
static_assert(History::Relevant(XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR, 1));
static_assert(FetchCoverage::kAll == FetchUploadPlan::kAll);

void ContextRanges() {
  History state;
  assert(!state.Take());
  unsigned valid = 0;
  for (uint32_t first = 0x2000; first < 0x2800; ++first) {
    bool overlaps = false;
    for (uint32_t last = first; last < 0x2800; ++last) {
      for (auto reg : DrawPipelineInputs::kRegisters) overlaps |= reg == last;
      for (auto reg : TriangleRasterInputs::kRegisters) overlaps |= reg == last;
      state.Establish();
      state.Write(first, last - first + 1);
      bool inherit = state.Take();
      if (overlaps) assert(!inherit);
      valid += inherit;
      assert(!state.Take());
    }
  }
  assert(valid != 0);
  state.Establish();
  state.Write(0x2000, UINT32_MAX);
  assert(!state.Take());
  state.Establish();
  state.Forget();
  assert(!state.Take());
  assert(History::Relevant(0x2800, 1));
  assert(History::Relevant(0x1fff, 2));
  assert(History::Relevant(0x2000, 0));
}

void FetchPages() {
  constexpr uint32_t all = FetchCoverage::kAll;
  for (uint32_t first = 0; first < 192; ++first) {
    uint32_t mask = all;
    for (uint32_t last = first; last < 192; ++last) {
      mask &= ~(1u << (last / 16));
      for (uint32_t lines : {all, 0x801u, 0u, 0x555u, 0xAAAu}) {
        assert(FetchCoverage::AfterWrite(lines, first, last - first + 1) ==
               (mask & lines));
      }
    }
  }
  assert(!FetchCoverage::AfterWrite(all, 190, 3));
  assert(!FetchCoverage::AfterWrite(all, UINT32_MAX, 1));
  assert(!FetchCoverage::AfterWrite(all, 0, UINT32_MAX));

  std::mt19937 rng(24835);
  alignas(64) std::array<uint32_t, 192> guest{};
  alignas(64) std::array<uint8_t, 768> uploaded{};
  uint32_t current = 0;
  int reused = 0;
  uint32_t needed = 0x801;
  for (int i = 0; i < 400000; ++i) {
    if (!(rng() % 19)) needed = (rng() & all) | 1;
    if (!(rng() % 59)) current = 0;  // new frame
    for (unsigned p = rng() % 5; p; --p) {
      uint32_t first = rng() % 192;
      uint32_t n = std::min(192u - first, uint32_t(1 + rng() % 16));
      for (uint32_t j = 0; j < n; ++j) guest[first + j] = uint32_t(rng());
      current = FetchCoverage::AfterWrite(current, first, n);
    }
    if (needed & ~current) {
      uploaded.fill(0x5C);
      FetchUploadPlan::Copy(uploaded.data(), guest.data(), needed);
      current = needed;
    } else {
      ++reused;
    }
    for (int line = 0; line < 12; ++line) {
      if (needed & (1u << line)) {
        assert(!std::memcmp(guest.data() + 16 * line,
                            uploaded.data() + 64 * line, 64));
      }
    }
  }
  assert(reused > 0);
}

void Activity() {
  using namespace xe::frame_activity;
  struct {
    int16_t thumb_lx, thumb_ly, thumb_rx, thumb_ry;
    uint8_t left_trigger, right_trigger;
  } pad{-8000, 0, 8000, 0, 0, 35};
  assert(!Active(pad));
  pad.thumb_rx = -8001;
  assert(Active(pad));
  pad.thumb_rx = 0;
  pad.right_trigger = 36;
  assert(Active(pad));
  Mark();
  Mark();
  assert(Take() && !Take());
  assert(Classify(pad) == (kActive | kRT));
  Mark(Classify(pad));
  pad.right_trigger = 0;
  pad.thumb_ry = -19999;
  assert(Classify(pad) == kActive);
  pad.thumb_ry = -20000;
  assert(Classify(pad) == (kActive | kStrongRight));
  Mark(Classify(pad));
  pad.thumb_ry = 0;
  pad.thumb_ly = 8001;
  assert(Classify(pad) == (kActive | kLeft));
  Mark(Classify(pad));
  assert(Take() == 15 && !Take());
  pad.thumb_rx = 20000;
  assert(Classify(pad) == 7);
  pad.thumb_rx = -32768;
  assert(Classify(pad) == 7);
  pad.thumb_rx = pad.thumb_ly = 0;
  pad.left_trigger = 36;
  assert(Classify(pad) == 1);
  pad.left_trigger = 35;
  Mark(Classify(pad));
  assert(!Take());
  Work<4> seq;
  seq.Record(0, 43, false);
  seq.Record(1, 108, true);
  seq.Record(2, 108, false);
  seq.Record(3, 8108, 13);
  seq.Record(4, 8208, 15);
  assert(seq.Actions() == "10df");
  assert(seq.Activity() == "1011" && seq.Draws() == "65,0,8000,100");
  seq.Reset();
  seq.Record(1, 9000, true);
  assert(seq.Actions() == "1000");
  assert(seq.Activity() == "1000" && seq.Draws() == "9000,0,0,0");
}

int main() {
  ContextRanges();
  FetchPages();
  Activity();
  std::puts("PASS fixed context ranges, fetch writes, bank changes and frame attribution");
}
