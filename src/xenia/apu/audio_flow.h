// Released under the BSD license. See LICENSE for details.
#ifndef XENIA_APU_AUDIO_FLOW_H_
#define XENIA_APU_AUDIO_FLOW_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xe::apu {

// Count transitions without keeping audio, memory addresses or per-sample logs.
// Each instance has one owner (decoder thread or submitter under render lock).
struct AudioFlow {
  uint32_t units = 0, zeros = 0, starts = 0, ends = 0;
  uint32_t longest_quiet = 0, longest_active = 0;
  uint32_t adjacent = 0, after6 = 0, after7 = 0, after13 = 0;
  uint32_t run = 0;
  bool quiet = true;

  void Push(bool silent) {
    ++units;
    zeros += silent;
    if (!silent) {
      if (!quiet) ++adjacent;
      if (quiet) {
        ++starts;
        after6 += run == 6;
        after7 += run == 7;
        after13 += run == 13;
      }
    } else if (!quiet) {
      ++ends;
    }
    run = (quiet == silent) ? run + 1 : 1;
    quiet = silent;
    auto& longest = silent ? longest_quiet : longest_active;
    if (run > longest) longest = run;
  }

  static bool Empty(const void* data, size_t bytes) {
    auto p = static_cast<const unsigned char*>(data);
    while (bytes >= sizeof(uint64_t)) {
      uint64_t bits;
      std::memcpy(&bits, p, sizeof(bits));
      if (bits) return false;
      p += sizeof(bits);
      bytes -= sizeof(bits);
    }
    while (bytes--) {
      if (*p++) return false;
    }
    return true;
  }

  AudioFlow Take() {
    const AudioFlow result = *this;
    *this = {};
    // Keep a run spanning two windows, but count its start just once.
    quiet = result.quiet;
    run = result.run;
    return result;
  }
};

}  // namespace xe::apu

#endif  // XENIA_APU_AUDIO_FLOW_H_
