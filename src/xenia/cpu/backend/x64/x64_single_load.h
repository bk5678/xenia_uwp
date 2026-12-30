/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_BACKEND_X64_X64_SINGLE_LOAD_H_
#define XENIA_CPU_BACKEND_X64_X64_SINGLE_LOAD_H_

#include "third_party/xbyak/xbyak/xbyak.h"

namespace xe::cpu::backend::x64::single_load {

// The guest bits are in ECX and the low lane of dst. Test for NaN on
// the integer side while moving to XMM. Dropping the sign maps either
// infinity to 0xFF000000 and both kinds of NaN above it.
template <typename Emitter>
void Expand(Emitter& e, Xbyak::Xmm dst, Xbyak::Label& nan,
            Xbyak::Label& resume) {
  e.lea(e.eax, e.ptr[e.rcx + e.rcx]);
  e.cmp(e.eax, 0xFF000000u);
  e.ja(nan, e.T_NEAR);
  e.vcvtss2sd(dst, dst);
  e.L(resume);
}

// Keep the same unordered comparison and exception status on the cold
// path. Restore the original signaling bit after x86 quiets the payload.
template <typename Emitter>
void ExpandNaN(Emitter& e, Xbyak::Xmm dst, Xbyak::Label& resume) {
  e.vucomiss(dst, dst);
  e.vcvtss2sd(dst, dst);
  e.bt(e.ecx, 22);
  e.jc(resume, e.T_NEAR);
  e.vmovq(e.rax, dst);
  e.btr(e.rax, 51);
  e.vmovq(dst, e.rax);
  e.jmp(resume, e.T_NEAR);
}

}  // namespace xe::cpu::backend::x64::single_load

#endif  // XENIA_CPU_BACKEND_X64_X64_SINGLE_LOAD_H_
