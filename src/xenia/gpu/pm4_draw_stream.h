/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_PM4_DRAW_STREAM_H_
#define XENIA_GPU_PM4_DRAW_STREAM_H_

#include "xenia/gpu/pm4_register_run.h"

namespace xe::gpu {

// A release D3D12 reader for contiguous register and indexed draw packets.
// Commit the ring position before calling the backend. Draws can open a
// submission, so don't read (or even validate) a successor until the current
// draw returns. Never include an indirect buffer, bin change, wait or swap.
// Data referenced indirectly by a command is always read by the interpreter.
struct DrawStream {
  uint32_t bytes = 0;
  uint32_t writes = 0;
  uint32_t draws = 0;
  uint32_t skipped = 0;

  template <typename Write, typename Draw, typename Advance>
  static DrawStream Consume(uint8_t* ptr, uint32_t available, bool bin_visible,
                            Write write, Draw draw, Advance advance) {
    DrawStream out;
    if (reinterpret_cast<uintptr_t>(ptr) & 3u) return out;
    uint32_t pending = 0;
    for (unsigned i = 0; available >= 8 && i < 256; ++i) {
      const uint32_t packet = RegisterRun::Read(ptr);
      const uint32_t count = ((packet >> 16) & 0x3FFFu) + 1;
      const uint32_t size = (count + 1) * 4;
      if (size > available || !packet || packet == 0xCDCDCDCDu ||
          packet == 0x0BADF00Du) {
        break;
      }
      const bool type3 = (packet >> 30) == 3;
      const uint32_t opcode = (packet >> 8) & 0x7Fu;
      const bool token = opcode == xenos::PM4_DRAW_INDX;
      const bool indexed =
          type3 && (token || opcode == xenos::PM4_DRAW_INDX_2);
      // Only type 3 has a bin predicate. Preserve bit 0 of a type 0 index.
      const uint32_t plain = type3 ? packet & ~1u : packet;
      if (!indexed && !RegisterRun::Candidate(plain)) break;
      if (type3 && (packet & 1u) && !bin_visible) {
        // A rejected packet cannot access the data it references.
        ++out.skipped;
      } else if (indexed) {
        if (count != (token ? 4u : 3u)) break;
        const uint8_t* values = ptr + (token ? 8 : 4);
        reg::VGT_DRAW_INITIATOR initiator;
        initiator.value = RegisterRun::Read(values);
        if (initiator.source_select != xenos::SourceSelect::kDMA) break;
        const uint32_t base = RegisterRun::Read(values + 4);
        reg::VGT_DMA_SIZE dma;
        dma.value = RegisterRun::Read(values + 8);
        advance(pending + size);
        pending = 0;
        ++out.draws;
        out.bytes += size;
        if (!draw(initiator, base, dma, token)) return out;
        ptr += size;
        available -= size;
        continue;
      } else {
        uint32_t first, words;
        uint8_t* payload;
        if (!RegisterRun::Decode(plain, ptr, count, first, words, payload)) {
          break;
        }
        write(first, reinterpret_cast<uint32_t*>(payload), words);
        ++out.writes;
      }
      pending += size;
      out.bytes += size;
      ptr += size;
      available -= size;
    }
    if (pending) advance(pending);
    return out;
  }
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_PM4_DRAW_STREAM_H_
