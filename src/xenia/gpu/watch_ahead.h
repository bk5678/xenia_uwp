// Released under the BSD license in LICENSE.
#ifndef XENIA_GPU_WATCH_AHEAD_H_
#define XENIA_GPU_WATCH_AHEAD_H_

#include <array>
#include <bit>
#include <cstdint>

namespace xe::gpu {

// The caller owns the physical-memory lock throughout. Hints affect only
// the timing of write watches, never page validity, data, or GPU copies.
// Every real request still checks its full range and arms all its watches.
class WatchAhead {
 public:
  struct Stats {
    uint32_t groups = 0, pages = 0, used = 0, revoked = 0;
  };
  struct Range {
    uint32_t first, last;
    bool operator==(const Range&) const = default;
  };
  void Begin(unsigned width) {
    if (width != 4 && width != 8 && width != 16) width = 0;
    if (width != width_) {
      blocks_.fill({});
      stats_ = {};
    }
    width_ = width;
    ++frame_;
  }
  Stats Take() {
    const auto s = stats_;
    stats_ = {};
    return s;
  }
  void Invalidate(unsigned i, uint64_t mask, uint64_t cpu, bool exact) {
    if (!width_ || i >= blocks_.size()) return;
    auto& b = blocks_[i];
    stats_.revoked += std::popcount(b.pending & mask);
    b.pending &= ~mask;
    if (b.frame != frame_) {
      b.tried = b.recent = 0;
      b.frame = frame_;
    }
    b.recent = (b.recent & ~mask) | (exact ? 0 : (cpu & mask));
  }
  template <class Writable>
  Range Arm(Range r, uint64_t unavailable, Writable writable) {
    if (!width_ || r.first > r.last || r.last >= 2048u * 64 ||
        (r.first >> 6) != (r.last >> 6)) return r;
    auto& b = blocks_[r.first >> 6];
    const uint64_t actual = Mask(r.first, r.last);
    stats_.used += std::popcount(b.pending & actual);
    b.pending &= ~actual;
    if (b.frame != frame_ || r.first / width_ != r.last / width_) return r;
    b.recent &= ~actual;
    const unsigned base = r.first & ~(width_ - 1);
    const auto available = b.recent & ~unavailable & ~b.tried & ~b.pending &
                           ~actual & Mask(base, base + width_ - 1);
    Range proposed = r;
    while (proposed.first > base &&
           (available & Bit(proposed.first - 1))) --proposed.first;
    while (proposed.last + 1 < base + width_ &&
           (available & Bit(proposed.last + 1))) ++proposed.last;
    if (proposed == r || !writable(proposed.first, proposed.last)) return r;
    const uint64_t extra = Mask(proposed.first, proposed.last) & ~actual;
    b.tried |= extra;
    b.pending |= extra;
    ++stats_.groups;
    stats_.pages += std::popcount(extra);
    return proposed;
  }

 private:
  static uint64_t Bit(unsigned i) { return uint64_t(1) << (i & 63); }
  static uint64_t Mask(unsigned a, unsigned b) {
    return (UINT64_MAX << (a & 63)) & (UINT64_MAX >> (63 - (b & 63)));
  }
  struct Block {
    uint64_t recent = 0, tried = 0, pending = 0;
    uint32_t frame = 0;
  };
  std::array<Block, 2048> blocks_{};
  Stats stats_{};
  unsigned width_ = 0;
  uint32_t frame_ = 0;
};
}  // namespace xe::gpu
#endif  // XENIA_GPU_WATCH_AHEAD_H_
