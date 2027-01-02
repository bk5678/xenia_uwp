/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_APU_XMA_PROGRESS_H_
#define XENIA_APU_XMA_PROGRESS_H_

#include <array>
#include <cstdint>
#include <cstring>

#include "xenia/apu/audio_flow.h"

namespace xe::apu::xma_progress {

// After a normal decode always leave guest-owned words alone, even if
// the mixer publishes a new cursor between our final read and the stores.
// Clear is separate and intentionally resets both cursors. Complete the
// status writes before publishing the new write head in word 0.
using Encoded = std::array<uint32_t, 16>;
inline void Commit(void* context, const Encoded& pending) {
  auto* dst = static_cast<uint8_t*>(context);
  for (unsigned i : {2u, 4u, 1u, 0u}) {
    std::memcpy(dst + 4 * i, &pending[i], 4);
  }
}

struct Counts {
  uint32_t updates = 0, equal = 0, wraps = 0, moved = 0;
  uint32_t known = 0, nonzero = 0, cleared = 0, conflict = 0;
  uint32_t delta4 = 0, delta8 = 0, low = 0;
};

// Track activity flags for the 31 possible 256-byte output blocks. No
// sample retention. Inspect only already written, consumed blocks of an
// unchanged ring, immediately before the decoder reuses them.
struct Witness {
  uint32_t base = 0, blocks = 0, read = 0, known = 0, active = 0;
  void Before(uint32_t key, unsigned n, unsigned next, unsigned write,
              const uint8_t* ring, Counts& c) {
    if (!ring || !n || n > 31 || next >= n || write >= n) {
      *this = {};
      return;
    }
    if (n != blocks || key != base) {
      *this = {key, n, next, 0, 0};
      return;
    }
    ++c.updates;
    const unsigned count = (next + n - read) % n;
    c.delta4 += count == 4;
    c.delta8 += count == 8;
    c.equal += count == 0;
    c.moved += count;
    c.wraps += next < read;
    c.low += (write + n - next) % n < 4;
    for (; read != next; read = (read + 1) % n) {
      uint32_t mask = 1u << read;
      if (known & mask) {
        ++c.known;
        bool silent = AudioFlow::Empty(ring + (read << 8), 256);
        c.nonzero += !silent;
        c.cleared += silent && (active & mask);
        known &= ~mask;
      }
    }
  }

  void Wrote(unsigned first, unsigned count, const uint8_t* bytes) {
    if (!blocks || first >= blocks || count > blocks) return;
    for (unsigned i = 0; i < count; ++i) {
      const uint32_t mask = 1u << ((first + i) % blocks);
      known |= mask;
      if (AudioFlow::Empty(bytes + (i << 8), 256)) {
        active &= ~mask;
      } else {
        active |= mask;
      }
    }
  }
};
}  // namespace xe::apu::xma_progress
#endif  // XENIA_APU_XMA_PROGRESS_H_
