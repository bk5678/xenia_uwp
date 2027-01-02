// Released under the BSD license in LICENSE.
#ifndef XENIA_CPU_BACKEND_X64_X64_VOICE_PERMUTE_H_
#define XENIA_CPU_BACKEND_X64_X64_VOICE_PERMUTE_H_

#include "xenia/base/mixer_audit.h"
#include "xenia/cpu/backend/x64/x64_op.h"

namespace xe::cpu::backend::x64::voice_permute {

// Materialize all 16 control bytes at the instruction. Do not depend on
// a process-wide constant table or the stack constant scratch slot.
inline void Bits(X64Emitter& e, const Xmm& dst, const vec128_t& mask) {
  e.mov(e.rax, mask.low);
  e.vmovq(dst, e.rax);
  e.mov(e.rax, mask.high);
  e.vpinsrq(dst, dst, e.rax, 1);
}

template <class Source>
inline Xmm Input(X64Emitter& e, const Source& input, Xmm temp) {
  if (!input.is_constant) return input.reg();
  Bits(e, temp, input.constant());
  return temp;
}

// The 360 mixer assembles signed halfwords from unaligned vectors.
// Select each source independently, then combine two disjoint results.
// Sources may alias either each other or the destination. XMM0..3 and
// RAX are reserved by the backend and are never PPC registers.
template <class Args>
inline void Fixed(X64Emitter& e, const Args& i, vec128_t control) {
  vec128_t a{}, b{};
  for (unsigned j = 0; j < 16; ++j) {
    const uint8_t k = control.u8[j] & 31;
    a.u8[j] = k < 16 ? k : 0x80;
    b.u8[j] = k < 16 ? 0x80 : k - 16;
  }
  Bits(e, e.xmm2, a);
  Bits(e, e.xmm3, b);
  e.vpshufb(e.xmm0, Input(e, i.src2, e.xmm0), e.xmm2);
  e.vpshufb(e.xmm1, Input(e, i.src3, e.xmm1), e.xmm3);
  e.vpor(i.dest, e.xmm0, e.xmm1);
}

template <class Args>
inline bool Words(X64Emitter& e, const Args& i) {
  if (!mixer_audit::VoiceLanes() || !i.src1.is_constant) return false;
  vec128_t m{};
  for (unsigned j = 0; j < 16; ++j) {
    const unsigned from = (uint32_t(i.src1.constant()) >> (8 * (j / 4))) & 7;
    m.u8[j] = uint8_t(4 * from + j % 4);
  }
  Fixed(e, i, m);
  return true;
}

template <class Args>
inline bool Vector(X64Emitter& e, const Args& i) {
  if (!mixer_audit::VoiceLanes()) return false;
  if (i.instr->flags == hir::INT16_TYPE && i.src1.is_constant) {
    vec128_t m{};
    for (unsigned j = 0; j < 16; ++j) {
      const unsigned from = (i.src1.constant().u16[j / 2] & 15) ^ 1;
      m.u8[j] = uint8_t(2 * from + j % 2);
    }
    Fixed(e, i, m);
    return true;
  }
  if (i.instr->flags != hir::INT8_TYPE) return false;
  if (i.src1.is_constant) {
    vec128_t m = i.src1.constant();
    for (auto& k : m.u8) k = uint8_t((k & 31) ^ 3);
    Fixed(e, i, m);
  } else {
    Bits(e, e.xmm2, vec128b(31));
    e.vpand(e.xmm2, i.src1, e.xmm2);
    Bits(e, e.xmm3, vec128b(3));
    e.vpxor(e.xmm2, e.xmm3);
    Bits(e, e.xmm3, vec128b(15));
    e.vpcmpgtb(e.xmm3, e.xmm2, e.xmm3);
    e.vpshufb(e.xmm0, Input(e, i.src2, e.xmm0), e.xmm2);
    e.vpshufb(e.xmm1, Input(e, i.src3, e.xmm1), e.xmm2);
    e.vpandn(e.xmm0, e.xmm3, e.xmm0);
    e.vpand(e.xmm1, e.xmm3);
    e.vpor(i.dest, e.xmm0, e.xmm1);
  }
  return true;
}
}  // namespace xe::cpu::backend::x64::voice_permute

#endif  // XENIA_CPU_BACKEND_X64_X64_VOICE_PERMUTE_H_
