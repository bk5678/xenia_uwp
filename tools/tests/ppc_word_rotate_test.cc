// A direct oracle using a duplicated word, including high source bits.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

#include "xenia/cpu/ppc/ppc_word_rotate.h"

using Rotation = xe::cpu::ppc::WordRotate;
static uint64_t Apply(uint64_t value, unsigned shift, uint32_t mask) {
  switch (Rotation::Select(shift, mask)) {
    case Rotation::Kind::kMask:
      return value & mask;
    case Rotation::Kind::kLeft:
      return (value << shift) & Rotation::LeftMask(shift, mask);
    case Rotation::Kind::kRight:
      return (value >> (32 - shift)) & mask;
    case Rotation::Kind::kRotate:
      return std::rotl(uint32_t(value), int(shift)) & mask;
  }
  return UINT64_MAX;
}
int main() {
  std::mt19937_64 rng(99577);
  unsigned runs = 0;
  for (unsigned mb = 0; mb < 32; ++mb) {
    for (unsigned me = mb; me < 32; ++me) {
      const uint32_t mask = (UINT32_MAX >> mb) & (UINT32_MAX << (31 - me));
      for (unsigned shift = 0; shift < 32; ++shift) {
        for (unsigned i = 0; i < 320; ++i) {
          const uint64_t x = i < 64 ? uint64_t(1) << i : rng();
          const uint64_t dst = rng();
          const uint64_t repeated = (x << 32) | uint32_t(x);
          const auto want = std::rotl(repeated, int(shift)) & mask;
          const auto actual = Apply(x, shift, mask);
          assert(actual == want);
          const uint64_t keep = dst & ~uint64_t(mask);
          assert((actual | keep) == (want | keep));
          ++runs;
        }
      }
    }
  }
  std::printf("Checked %u masked word rotations and insertions\n", runs);
}
