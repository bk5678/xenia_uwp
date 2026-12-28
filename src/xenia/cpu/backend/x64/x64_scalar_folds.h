/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_BACKEND_X64_X64_SCALAR_FOLDS_H_
#define XENIA_CPU_BACKEND_X64_X64_SCALAR_FOLDS_H_

#include <cstddef>
#include <cstdint>

#include "third_party/xbyak/xbyak/xbyak.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/ppc/ppc_context.h"

namespace xe::cpu::backend::x64::scalar_folds {
using namespace xe::cpu::hir;

inline bool SingleNextUse(const Instr* i, const Instr* next) {
  if (!next || next->block != i->block || next->backend_flags || next->flags ||
      !next->dest || !i->dest || next->src1.value != i->dest) {
    return false;
  }
  const auto* use = i->dest->use_head;
  return use && use->instr == next && !use->next;
}

// Fold a narrow read, or a truncation immediately followed by an extension,
// into one host instruction. Only a private context slot can be read at a
// smaller width. Never narrow a guest memory access or cross an observer.
template <typename Emitter>
bool TryInteger(Emitter& e, const Instr* first, const Instr** after) {
  if (first->flags || first->backend_flags || !first->dest) return false;
  const bool context = first->opcode->num == OPCODE_LOAD_CONTEXT;
  const auto* trunc = context ? first->next : first;
  if (!trunc || trunc->opcode->num != OPCODE_TRUNCATE || trunc->flags ||
      trunc->backend_flags || !trunc->dest || trunc->dest->IsConstant()) {
    return false;
  }
  const auto* input = trunc->src1.value;
  if (!input || input->IsConstant() ||
      (input->type != INT32_TYPE && input->type != INT64_TYPE)) {
    return false;
  }
  if (context) {
    constexpr size_t base = offsetof(ppc::PPCContext, r);
    const uint64_t slot = first->src1.offset - base;
    if (slot >= 32 * 8 || slot % 8 || input->type != INT64_TYPE ||
        !SingleNextUse(first, trunc)) {
      return false;
    }
  }
  const auto narrow = trunc->dest->type;
  if ((narrow != INT8_TYPE && narrow != INT16_TYPE && narrow != INT32_TYPE) ||
      narrow == input->type) {
    return false;
  }
  const auto* next = trunc->next;
  const bool widen =
      next && (next->opcode->num == OPCODE_ZERO_EXTEND ||
               next->opcode->num == OPCODE_SIGN_EXTEND) &&
      SingleNextUse(trunc, next) && !next->dest->IsConstant() &&
      (next->dest->type == INT64_TYPE ||
       (next->dest->type == INT32_TYPE && narrow != INT32_TYPE));
  if (!context && !widen) return false;
  const auto* last = widen ? next : trunc;
  if (uint32_t(last->dest->reg.index) >= Emitter::GPR_COUNT ||
      (!context && uint32_t(input->reg.index) >= Emitter::GPR_COUNT)) {
    return false;
  }
  const bool sign = widen && next->opcode->num == OPCODE_SIGN_EXTEND;
  Xbyak::Reg64 dst;
  e.SetupReg(last->dest, dst);
  auto emit = [&](const auto& src) {
    if (narrow == INT32_TYPE) {
      if (sign) {
        e.movsxd(dst, src);
      } else {
        e.mov(dst.cvt32(), src);
      }
    } else if (!sign) {
      e.movzx(dst.cvt32(), src);
    } else if (last->dest->type == INT64_TYPE) {
      e.movsx(dst, src);
    } else {
      e.movsx(dst.cvt32(), src);
    }
  };
  if (context) {
    auto mem = e.GetContextReg() + uint32_t(first->src1.offset);
    if (narrow == INT8_TYPE) {
      emit(e.byte[mem]);
    } else if (narrow == INT16_TYPE) {
      emit(e.word[mem]);
    } else {
      emit(e.dword[mem]);
    }
  } else {
    Xbyak::Reg64 src;
    e.SetupReg(input, src);
    if (narrow == INT8_TYPE) {
      emit(src.cvt8());
    } else if (narrow == INT16_TYPE) {
      emit(src.cvt16());
    } else {
      emit(src.cvt32());
    }
  }
  *after = last->next;
  return true;
}

// Preserve the stock converter's signaling bit on NaNs. Ordinary numbers and
// infinities never have to leave XMM registers. The unordered test must come
// before the conversion, since allocation can alias the input and result.
template <typename Emitter, typename Prepare>
bool TryFloat(Emitter& e, const Instr* i, Prepare prepare) {
  if (i->opcode->num != OPCODE_CONVERT || i->backend_flags ||
      (i->flags != 0 && i->flags != ROUND_DYNAMIC) || !i->src1.value ||
      !i->dest || i->src1.value->IsConstant() || i->dest->IsConstant() ||
      uint32_t(i->dest->reg.index) >= Emitter::XMM_COUNT ||
      uint32_t(i->src1.value->reg.index) >= Emitter::XMM_COUNT) {
    return false;
  }
  const auto in = i->src1.value->type;
  const auto out = i->dest->type;
  const bool expand = in == FLOAT32_TYPE && out == FLOAT64_TYPE;
  if (!expand && !(in == FLOAT64_TYPE && out == FLOAT32_TYPE)) return false;
  Xbyak::Xmm src, dst;
  e.SetupReg(i->src1.value, src);
  e.SetupReg(i->dest, dst);
  prepare();
  auto& resume = e.NewCachedLabel();
  auto& cold = e.AddToTail(
      [src, dst, expand, &resume](Emitter& a, Xbyak::Label& label) {
        a.L(label);
        if (expand) {
          a.vmovd(a.eax, src);
          a.vcvtss2sd(dst, src);
          a.vmovq(a.rcx, dst);
          a.btr(a.rcx, 51);
          a.shr(a.eax, 22);
          a.and_(a.eax, 1);
          a.shl(a.rax, 51);
          a.or_(a.rcx, a.rax);
          a.vmovq(dst, a.rcx);
        } else {
          a.vmovq(a.rax, src);
          a.vcvtsd2ss(dst, src);
          a.vmovd(a.ecx, dst);
          a.and_(a.ecx, ~(1u << 22));
          a.shr(a.rax, 29);
          a.and_(a.eax, 1u << 22);
          a.or_(a.ecx, a.eax);
          a.vmovd(dst, a.ecx);
        }
        a.jmp(resume, a.T_NEAR);
      });
  if (expand) {
    e.vucomiss(src, src);
    e.jp(cold, e.T_NEAR);
    e.vcvtss2sd(dst, src);
  } else {
    e.vucomisd(src, src);
    e.jp(cold, e.T_NEAR);
    e.vcvtsd2ss(dst, src);
  }
  e.L(resume);
  return true;
}
}  // namespace xe::cpu::backend::x64::scalar_folds

#endif  // XENIA_CPU_BACKEND_X64_X64_SCALAR_FOLDS_H_
