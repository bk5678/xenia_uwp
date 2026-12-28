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

#if XE_ARCH_AMD64
#include <immintrin.h>
#endif

namespace xe::gpu {

// A release D3D12 reader for contiguous register writes and draws.
// Commit the ring position before calling the backend. Draws can open a
// submission, so don't read (or even validate) a successor until the current
// draw returns. Never include an indirect buffer, bin change, wait or swap.
// Data referenced indirectly by a command is always read by the interpreter.
struct DrawStream {
  uint32_t bytes = 0;
  uint32_t writes = 0;
  uint32_t draws = 0;
  uint32_t skipped = 0;

  // The caller has validated the full register bank and the payload.
  // Compare and install short constants with the same byte swaps. Never
  // read padding or the header of the next packet. An unsupported length
  // is left completely untouched for the regular copy.
  enum class Update { kUnsupported, kSame, kChanged };
  static Update Replace(uint32_t* dest, const uint32_t* src, uint32_t count) {
    if (count == 2) {
      const auto* bytes = reinterpret_cast<const uint8_t*>(src);
      const uint32_t a = RegisterRun::Read(bytes);
      const uint32_t b = RegisterRun::Read(bytes + 4);
      if (!((a ^ dest[0]) | (b ^ dest[1]))) return Update::kSame;
      dest[0] = a;
      dest[1] = b;
      return Update::kChanged;
    }
#if XE_ARCH_AMD64
    if (count == 4 || count == 6 || count == 8) {
      const auto shuffle = _mm_setr_epi8(
          3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
      auto* out = reinterpret_cast<__m128i*>(dest);
      auto* in = reinterpret_cast<const __m128i*>(src);
      const auto a = _mm_shuffle_epi8(_mm_loadu_si128(in), shuffle);
      auto diff = _mm_xor_si128(_mm_loadu_si128(out), a);
      if (count == 4) {
        if (_mm_testz_si128(diff, diff)) return Update::kSame;
      } else if (count == 6) {
        const auto b = _mm_shuffle_epi8(_mm_loadl_epi64(in + 1), shuffle);
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadl_epi64(out + 1), b));
        if (_mm_testz_si128(diff, diff)) return Update::kSame;
        _mm_storel_epi64(out + 1, b);
      } else {
        const auto b = _mm_shuffle_epi8(_mm_loadu_si128(in + 1), shuffle);
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(out + 1), b));
        if (_mm_testz_si128(diff, diff)) return Update::kSame;
        _mm_storeu_si128(out + 1, b);
      }
      _mm_storeu_si128(out, a);
      return Update::kChanged;
    }
#endif
    return Update::kUnsupported;
  }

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
      const bool draw_packet =
          type3 && (token || opcode == xenos::PM4_DRAW_INDX_2);
      const bool nop = type3 && opcode == xenos::PM4_NOP;
      // Only type 3 has a bin predicate. Preserve bit 0 of a type 0 index.
      const uint32_t plain = type3 ? packet & ~1u : packet;
      if (!draw_packet && !nop && !RegisterRun::Candidate(plain)) break;
      if (nop || (type3 && (packet & 1u) && !bin_visible)) {
        // Padding and rejected packets must never read a payload.
        ++out.skipped;
      } else if (draw_packet) {
        const uint32_t header_words = token ? 2u : 1u;
        if (count < header_words) break;
        const uint8_t* values = ptr + header_words * 4;
        reg::VGT_DRAW_INITIATOR initiator;
        initiator.value = RegisterRun::Read(values);
        uint32_t base = 0;
        reg::VGT_DMA_SIZE dma{};
        if (initiator.source_select == xenos::SourceSelect::kDMA) {
          if (count != header_words + 2) break;
          base = RegisterRun::Read(values + 4);
          dma.value = RegisterRun::Read(values + 8);
        } else if (initiator.source_select != xenos::SourceSelect::kAutoIndex ||
                   count != header_words) {
          break;
        }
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
