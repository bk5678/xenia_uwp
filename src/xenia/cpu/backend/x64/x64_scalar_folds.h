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

// A shift followed by a low-word mask often implements a field extract
// or a scaled index. If the high source bits cannot reach the result, a
// 32-bit destination both performs the operation and clears the high half.
template <typename Emitter>
bool TryMaskedShift(Emitter& e, const Instr* first, const Instr** after) {
  const bool left = first->opcode->num == OPCODE_SHL;
  if ((!left && first->opcode->num != OPCODE_SHR) || first->flags ||
      first->backend_flags || !first->dest ||
      first->dest->type != INT64_TYPE || !first->next ||
      first->next->opcode->num != OPCODE_AND ||
      !SingleNextUse(first, first->next)) {
    return false;
  }
  const auto* input = first->src1.value;
  const auto* amount = first->src2.value;
  const auto* last = first->next;
  const auto* mask = last->src2.value;
  if (!input || input->IsConstant() || input->type != INT64_TYPE ||
      !amount || !amount->IsConstant() || amount->type != INT8_TYPE ||
      !mask || !mask->IsConstant() || mask->type != INT64_TYPE ||
      uint64_t(mask->constant.i64) > UINT32_MAX ||
      last->dest->type != INT64_TYPE || last->dest->IsConstant() ||
      uint32_t(input->reg.index) >= Emitter::GPR_COUNT ||
      uint32_t(last->dest->reg.index) >= Emitter::GPR_COUNT) {
    return false;
  }
  const uint8_t shift = uint8_t(amount->constant.i8);
  if (!shift || shift >= 32) return false;
  const uint32_t keep = uint32_t(mask->constant.i64);
  const uint32_t live = left ? UINT32_MAX << shift : UINT32_MAX >> shift;
  if (!left && (keep & ~live)) return false;
  Xbyak::Reg64 src, dst;
  e.SetupReg(input, src);
  e.SetupReg(last->dest, dst);
  if (left && shift <= 3 && (keep & live) == live) {
    e.lea(dst.cvt32(), e.ptr[src * (1 << shift)]);
  } else {
    if (src.getIdx() != dst.getIdx()) e.mov(dst.cvt32(), src.cvt32());
    if (left) {
      e.shl(dst.cvt32(), shift);
    } else {
      e.shr(dst.cvt32(), shift);
    }
    if ((keep & live) != live) e.and_(dst.cvt32(), keep);
  }
  *after = last->next;
  return true;
}

// A 32-bit rotate writes its entire destination and clears the upper
// half. Preserve the original shift count even if it aliases the result.
// The allocator reserves RCX for transient counts.
template <typename Emitter>
bool TryRotateWord(Emitter& e, const Instr* first, const Instr** after) {
  if (first->opcode->num != OPCODE_TRUNCATE || first->flags ||
      first->backend_flags || !first->dest || first->dest->type != INT32_TYPE ||
      !first->next || first->next->opcode->num != OPCODE_ROTATE_LEFT ||
      !SingleNextUse(first, first->next)) return false;
  const auto* src = first->src1.value;
  const auto* rot = first->next;
  const auto* amount = rot->src2.value;
  if (!src || src->IsConstant() || src->type != INT64_TYPE ||
      uint32_t(src->reg.index) >= Emitter::GPR_COUNT ||
      rot->dest->type != INT32_TYPE || !amount || amount->type != INT8_TYPE ||
      (!amount->IsConstant() &&
       uint32_t(amount->reg.index) >= Emitter::GPR_COUNT)) return false;
  uint32_t mask = UINT32_MAX;
  const Instr* last = rot;
  if (rot->next && rot->next->opcode->num == OPCODE_AND) {
    const auto* m = rot->next;
    if (!SingleNextUse(rot, m) || m->dest->type != INT32_TYPE ||
        !m->src2.value || m->src2.value->type != INT32_TYPE ||
        !m->src2.value->IsConstant()) return false;
    mask = m->src2.value->constant.u32;
    last = m;
  }
  const Instr* ext = last->next;
  if (!ext || ext->opcode->num != OPCODE_ZERO_EXTEND ||
      !SingleNextUse(last, ext) || ext->dest->type != INT64_TYPE ||
      ext->dest->IsConstant() ||
      uint32_t(ext->dest->reg.index) >= Emitter::GPR_COUNT) return false;
  Xbyak::Reg64 input, output;
  e.SetupReg(src, input);
  e.SetupReg(ext->dest, output);
  if (!amount->IsConstant()) {
    Xbyak::Reg64 count;
    e.SetupReg(amount, count);
    e.mov(e.ecx, count.cvt32());
  }
  // Also clear the high half when the count is zero, a legal no-op.
  e.mov(output.cvt32(), input.cvt32());
  if (amount->IsConstant()) {
    e.rol(output.cvt32(), uint8_t(amount->constant.u8 & 31));
  } else {
    e.rol(output.cvt32(), e.cl);
  }
  if (mask != UINT32_MAX) e.and_(output.cvt32(), mask);
  *after = ext->next;
  return true;
}

// Preserve the stock converter's signaling bit on NaNs. Ordinary numbers and
// infinities never have to leave XMM registers. The unordered test must come
// before the conversion, since allocation can alias the input and result.
template <typename Emitter, typename Prepare>
bool TryFloat(Emitter& e, const Instr* i, Prepare prepare,
              bool round_to_single = false) {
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
  // With rounding enabled, TO_SINGLE has already used CVTSD2SS and
  // CVTSS2SD. It cannot produce a signaling NaN. Keep the conversion,
  // including its rounding and status effects, but skip the signaling
  // bit repair test on these proven results only.
  if (!expand && round_to_single) {
    const auto* def = i->src1.value->def;
    if (def && def->block == i->block && !def->flags &&
        !def->backend_flags && def->dest == i->src1.value &&
        def->opcode->num == OPCODE_TO_SINGLE) {
      e.vcvtsd2ss(dst, src);
      return true;
    }
  }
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
