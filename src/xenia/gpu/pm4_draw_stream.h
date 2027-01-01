/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_PM4_DRAW_STREAM_H_
#define XENIA_GPU_PM4_DRAW_STREAM_H_

#include <cstddef>
#include <type_traits>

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
  uint32_t padding = 0;
  uint32_t forwarded = 0;
  uint32_t events = 0;
  // Zero is a one-word no-op in the extended path. A nonzero value has
  // been read but not consumed. Dispatch it before any other command.
  uint32_t header = 0;
  bool failed = false;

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

  static_assert((0x0BADF00Du & 0x8000u) != 0);  // Never a normal type 0.

  template <typename Write, typename Draw, typename Advance,
            typename Forward = std::nullptr_t>
  static DrawStream Consume(uint8_t* ptr, uint32_t available, bool bin_visible,
                            Write write, Draw draw, Advance advance,
                            Forward forward = nullptr) {
    constexpr bool extended = !std::is_same_v<Forward, std::nullptr_t>;
    DrawStream out;
    if (reinterpret_cast<uintptr_t>(ptr) & 3u) return out;
    const uint32_t initial = available;
    uint32_t committed = available;
    for (unsigned i = 0; available >= 8 && i < 256; ++i) {
      const uint32_t packet = RegisterRun::Read(ptr);
      const uint32_t count = ((packet >> 16) & 0x3FFFu) + 1;
      const uint32_t size = (count + 1) * 4;
      if ((packet >> 30) != 3) {
        // Type 0 has no opcode, offset word or predicate. Preserve index
        // bit 0. Keep the common linear write independent of padding.
        const uint32_t first = packet & 0x7FFFu;
        if (!(packet & 0xC0008000u) && size <= available &&
            RegisterRun::Supported(first, count)) {
          write(first, reinterpret_cast<uint32_t*>(ptr + 4), count);
          ++out.writes;
          ptr += size;
          available -= size;
          continue;
        }
        // Type 2 has no count field. Both cases take the one-word no-op
        // branch without tracing. Repeat writes and special registers do not.
        if (extended && (!packet || (packet >> 30) == 2)) {
          ++out.padding;
          ptr += 4;
          available -= 4;
          continue;
        }
        out.header = packet;
        break;
      }
      if (size > available || packet == 0xCDCDCDCDu) {
        out.header = packet;
        break;
      }
      const uint32_t opcode = (packet >> 8) & 0x7Fu;
      const bool token = opcode == xenos::PM4_DRAW_INDX;
      const bool draw_packet = token || opcode == xenos::PM4_DRAW_INDX_2;
      const bool nop = opcode == xenos::PM4_NOP;
      const uint32_t plain = packet & ~1u;
      const bool hidden = (packet & 1u) && !bin_visible;
      if (!draw_packet && !nop && !RegisterRun::Candidate(plain)) {
        if constexpr (extended) {
          // Forward only exact payloads. Let the original handler
          // read memory at execution time and consume its own payload.
          if ((opcode == xenos::PM4_LOAD_ALU_CONSTANT && count == 3) ||
              (opcode == xenos::PM4_IM_LOAD && count == 2) ||
              ((opcode == xenos::PM4_INVALIDATE_STATE ||
                opcode == xenos::PM4_EVENT_WRITE) && count == 1)) {
            if (hidden) {
              ++out.skipped;
            } else {
              advance(committed - available + 4);
              committed = available - size;
              ++out.forwarded;
              out.events += opcode == xenos::PM4_EVENT_WRITE;
              if (!forward(opcode, packet, count)) {
                out.bytes = initial - committed;
                out.failed = true;
                return out;
              }
            }
            ptr += size;
            available -= size;
            continue;
          }
        }
        out.header = packet;
        break;
      }
      if (nop || hidden) {
        ++out.skipped;
      } else if (draw_packet) {
        const uint32_t header_words = token ? 2u : 1u;
        if (count < header_words) {
          out.header = packet;
          break;
        }
        const uint8_t* values = ptr + header_words * 4;
        reg::VGT_DRAW_INITIATOR initiator;
        initiator.value = RegisterRun::Read(values);
        uint32_t base = 0;
        reg::VGT_DMA_SIZE dma{};
        if (initiator.source_select == xenos::SourceSelect::kDMA) {
          if (count != header_words + 2) {
            out.header = packet;
            break;
          }
          base = RegisterRun::Read(values + 4);
          dma.value = RegisterRun::Read(values + 8);
        } else if (initiator.source_select != xenos::SourceSelect::kAutoIndex ||
                   count != header_words) {
          out.header = packet;
          break;
        }
        advance(committed - available + size);
        committed = available - size;
        ++out.draws;
        if (!draw(initiator, base, dma, token)) {
          out.bytes = initial - committed;
          return out;
        }
      } else {
        uint32_t first, words;
        uint8_t* payload;
        if (!RegisterRun::Decode(plain, ptr, count, first, words, payload)) {
          out.header = packet;
          break;
        }
        write(first, reinterpret_cast<uint32_t*>(payload), words);
        ++out.writes;
      }
      ptr += size;
      available -= size;
    }
    if (committed != available) advance(committed - available);
    out.bytes = initial - available;
    return out;
  }
};

}  // namespace xe::gpu

#endif  // XENIA_GPU_PM4_DRAW_STREAM_H_
