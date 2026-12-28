/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_BACKEND_X64_X64_WORD_ACCESS_H_
#define XENIA_CPU_BACKEND_X64_X64_WORD_ACCESS_H_

#include <cstdint>

#include "third_party/xbyak/xbyak/xbyak.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/ppc/ppc_context.h"

namespace xe::cpu::backend::x64::word_access {
using namespace xe::cpu::hir;

// The allocation pass has already decided which values are live. Only
// forward private, consecutive results. Preserve the one guest access,
// width, source location, address calculation and exception handling.
inline bool OnlyUse(const Instr* src, const Instr* consumer,
                    const Value* operand) {
  if (!src->dest || src->dest->IsConstant() || operand != src->dest ||
      consumer->block != src->block || consumer->backend_flags) {
    return false;
  }
  auto* use = src->dest->use_head;
  return use && use->instr == consumer && !use->next;
}

// Effective addresses are 32-bit for 64-bit guest sums, too. This is
// valid only when a single ordinary memory instruction consumes the sum.
// Keep the allocator's register and lifetime. An update-form instruction,
// observer, spill, carry or second use must still see the full result.
inline const Instr* AddressUse(const Instr* add, unsigned gprs) {
  const auto op = add->opcode->num;
  if ((op != OPCODE_ADD && op != OPCODE_SUB) ||
      add->flags || add->backend_flags ||
      !add->dest || add->dest->IsConstant() || add->dest->type != INT64_TYPE ||
      uint32_t(add->dest->reg.index) >= gprs || !add->dest->use_head) {
    return nullptr;
  }
  const auto* lhs = add->src1.value;
  const auto* rhs = add->src2.value;
  if (!lhs || !rhs || lhs->type != INT64_TYPE || rhs->type != INT64_TYPE ||
      lhs->IsConstant() || uint32_t(lhs->reg.index) >= gprs ||
      (op == OPCODE_SUB && !rhs->IsConstant()) ||
      (!rhs->IsConstant() && uint32_t(rhs->reg.index) >= gprs)) {
    return nullptr;
  }
  const auto* mem = add->dest->use_head->instr;
  if (!mem || (mem->opcode->num != OPCODE_LOAD &&
               mem->opcode->num != OPCODE_STORE) ||
      !OnlyUse(add, mem, mem->src1.value) ||
      (mem->flags & ~uint32_t(LOAD_STORE_BYTE_SWAP))) {
    return nullptr;
  }
  const auto* data = mem->opcode->num == OPCODE_LOAD ? mem->dest
                                                     : mem->src2.value;
  if (!data || (data->type != INT32_TYPE && data->type != INT64_TYPE)) {
    return nullptr;
  }
  // stfs and stfd may prepare the data *after* computing the address.
  const Instr* i = add->next;
  for (unsigned n = 0; i && i != mem && n < 3; ++n, i = i->next) {
    const auto op = i->opcode->num;
    if (i->block != add->block || i->backend_flags ||
        (op != OPCODE_LOAD_CONTEXT && op != OPCODE_CAST &&
         op != OPCODE_CONVERT && op != OPCODE_TRUNCATE)) {
      return nullptr;
    }
  }
  return i == mem ? mem : nullptr;
}

template <typename Emitter>
void EmitAddress(Emitter& e, const Instr* add) {
  Xbyak::Reg64 dst, lhs, rhs;
  e.SetupReg(add->dest, dst);
  e.SetupReg(add->src1.value, lhs);
  if (add->src2.value->IsConstant()) {
    uint32_t offset = uint32_t(add->src2.value->constant.i64);
    if (add->opcode->num == OPCODE_SUB) offset = 0u - offset;
    e.lea(dst.cvt32(), e.ptr[lhs + int32_t(offset)]);
  } else {
    e.SetupReg(add->src2.value, rhs);
    e.lea(dst.cvt32(), e.ptr[lhs + rhs]);
  }
}

struct Access {
  const Instr* memory = nullptr;
  const Instr* end = nullptr;
  const Value* value = nullptr;
  TypeName width = INT32_TYPE;
  bool swap = false;
  bool store = false;
  bool sign = false;
  const Instr* context = nullptr;
};

inline bool Match(const Instr* first, Access& out, unsigned gprs) {
  if (first->backend_flags || !first->dest || !first->next) return false;
  out.context = nullptr;
  if (first->opcode->num == OPCODE_LOAD_CONTEXT) {
    const auto* trunc = first->next;
    const uint64_t slot = first->src1.offset - offsetof(ppc::PPCContext, r);
    if (first->flags || first->dest->type != INT64_TYPE || slot >= 32 * 8 ||
        (slot & 7) || trunc->opcode->num != OPCODE_TRUNCATE ||
        !OnlyUse(first, trunc, trunc->src1.value) ||
        !trunc->dest || !trunc->next) return false;
    out.context = first;
    first = trunc;
  }
  const auto op = first->opcode->num;
  if (op != OPCODE_LOAD && op != OPCODE_LOAD_OFFSET && op != OPCODE_TRUNCATE) {
    return false;
  }
  out.store = op == OPCODE_TRUNCATE;
  out.width = first->dest->type;
  if (out.width != INT32_TYPE && out.width != INT16_TYPE &&
      out.width != INT8_TYPE) {
    return false;
  }
  auto* last = first;
  auto* t = first->next;
  const bool separate = t->opcode->num == OPCODE_BYTE_SWAP;
  if (separate) {
    if (t->flags || out.width == INT8_TYPE || !t->dest ||
        t->dest->type != out.width || !OnlyUse(first, t, t->src1.value)) {
      return false;
    }
    last = t;
    t = t->next;
    if (!t) return false;
  }
  const auto tail = t->opcode->num;
  if (out.store) {
    if (first->flags || (tail != OPCODE_STORE && tail != OPCODE_STORE_OFFSET) ||
        !OnlyUse(last, t, tail == OPCODE_STORE ? t->src2.value
                                               : t->src3.value)) {
      return false;
    }
    out.memory = t;
    out.value = first->src1.value;
    out.sign = false;
  } else {
    out.sign = tail == OPCODE_SIGN_EXTEND;
    if ((!out.sign && tail != OPCODE_ZERO_EXTEND) || t->flags ||
        !OnlyUse(last, t, t->src1.value)) {
      return false;
    }
    out.memory = first;
    out.value = t->dest;
  }
  const Instr* mem = out.memory;
  if (!out.value || out.value->type != INT64_TYPE || out.value->IsConstant() ||
      uint32_t(out.value->reg.index) >= gprs ||
      (mem->flags & ~uint32_t(LOAD_STORE_BYTE_SWAP))) {
    return false;
  }
  const auto* base = mem->src1.value;
  if (!base || base->type != INT64_TYPE ||
      (!base->IsConstant() && uint32_t(base->reg.index) >= gprs)) {
    return false;
  }
  if (mem->opcode->num == OPCODE_LOAD_OFFSET ||
      mem->opcode->num == OPCODE_STORE_OFFSET) {
    const auto* offset = mem->src2.value;
    if (!offset || !offset->IsConstant() || offset->type != INT64_TYPE) {
      return false;
    }
  }
  out.swap = (mem->flags & LOAD_STORE_BYTE_SWAP) != 0;
  if (out.swap && (separate || out.width == INT8_TYPE)) return false;
  out.swap |= separate;
  out.end = t;
  return true;
}

// The allocator does not allocate RCX to guest values. The ordinary
// address helpers use RAX or RDX, and the operand may alias the base
// register. A swap on a store must never mutate the source register.
template <typename Emitter>
void Emit(Emitter& e, const Access& a, const Xbyak::RegExp& address,
          bool movbe) {
  Xbyak::Reg64 reg;
  if (a.context) {
    // The only user of this private GPR slot read is a narrow store.
    // Load its low word straight into the byte-swap scratch register.
    // No guest access is narrowed and no live register is clobbered.
    reg = e.rcx;
    e.mov(e.ecx, e.dword[e.GetContextReg() + uint32_t(a.context->src1.offset)]);
  } else {
    e.SetupReg(a.value, reg);
  }
  if (a.store) {
    if (a.width == INT8_TYPE) {
      e.mov(e.byte[address], reg.cvt8());
    } else if (a.width == INT16_TYPE) {
      if (!a.swap) {
        e.mov(e.word[address], reg.cvt16());
      } else if (movbe) {
        e.movbe(e.word[address], reg.cvt16());
      } else {
        if (!a.context) e.mov(e.ecx, reg.cvt32());
        e.ror(e.cx, 8);
        e.mov(e.word[address], e.cx);
      }
    } else if (!a.swap) {
      e.mov(e.dword[address], reg.cvt32());
    } else if (movbe) {
      e.movbe(e.dword[address], reg.cvt32());
    } else {
      if (!a.context) e.mov(e.ecx, reg.cvt32());
      e.bswap(e.ecx);
      e.mov(e.dword[address], e.ecx);
    }
    return;
  }
  if (a.width == INT8_TYPE) {
    if (a.sign) {
      e.movsx(reg, e.byte[address]);
    } else {
      e.movzx(reg.cvt32(), e.byte[address]);
    }
  } else if (a.width == INT16_TYPE) {
    if (!a.swap && a.sign) {
      e.movsx(reg, e.word[address]);
    } else {
      // Load a clean 32-bit register even when MOVBE is available. A
      // 16-bit MOVBE would retain stale bits and need another extension.
      e.movzx(reg.cvt32(), e.word[address]);
      if (a.swap) e.ror(reg.cvt16(), 8);
      if (a.sign) e.movsx(reg, reg.cvt16());
    }
  } else if (a.swap) {
    if (movbe) {
      e.movbe(reg.cvt32(), e.dword[address]);
    } else {
      e.mov(reg.cvt32(), e.dword[address]);
      e.bswap(reg.cvt32());
    }
    if (a.sign) e.movsxd(reg, reg.cvt32());
  } else if (a.sign) {
    e.movsxd(reg, e.dword[address]);
  } else {
    e.mov(reg.cvt32(), e.dword[address]);
  }
}
}  // namespace xe::cpu::backend::x64::word_access
#endif  // XENIA_CPU_BACKEND_X64_X64_WORD_ACCESS_H_
