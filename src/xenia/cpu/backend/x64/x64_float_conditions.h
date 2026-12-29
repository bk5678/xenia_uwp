/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_BACKEND_X64_X64_FLOAT_CONDITIONS_H_
#define XENIA_CPU_BACKEND_X64_X64_FLOAT_CONDITIONS_H_

#include <cstddef>
#include <cstdint>

#include "third_party/xbyak/xbyak/xbyak.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/hir/label.h"
#include "xenia/cpu/ppc/ppc_context.h"

namespace xe {
namespace cpu {
namespace backend {
namespace x64 {
namespace float_conditions {
using namespace xe::cpu::hir;

// Coalesce only a complete fcmpu/fcmpo field. Require every use to be
// accounted for, including a possible promoted predicate after the stores.
inline bool Local(const Instr* at, const Instr* a, const Instr* b = nullptr,
                  const Instr* c = nullptr) {
  if (!at->dest || at->dest->type != INT8_TYPE) return false;
  for (auto* use = at->dest->use_head; use; use = use->next) {
    if (a && use->instr == a) {
      a = nullptr;
    } else if (b && use->instr == b) {
      b = nullptr;
    } else if (c && use->instr == c) {
      c = nullptr;
    } else {
      return false;
    }
  }
  return !a && !b && !c;
}

template <typename Emitter, typename Fpu>
bool TryEmit(Emitter& e, const Instr* first, const Instr** tail, Fpu fpu) {
  constexpr Opcode ops[] = {
      OPCODE_IS_NAN,      OPCODE_IS_NAN,        OPCODE_OR,
      OPCODE_STORE_CONTEXT, OPCODE_XOR,         OPCODE_COMPARE_SLT,
      OPCODE_AND,         OPCODE_STORE_CONTEXT, OPCODE_COMPARE_SGT,
      OPCODE_AND,         OPCODE_STORE_CONTEXT, OPCODE_COMPARE_EQ,
      OPCODE_AND,         OPCODE_STORE_CONTEXT};
  const Instr* seq[14];
  const Instr* next = first;
  for (size_t j = 0; j < 14; ++j) {
    if (!next || next->block != first->block || next->flags ||
        next->backend_flags || next->opcode->num != ops[j]) {
      return false;
    }
    seq[j] = next;
    next = next->next;
  }
  // The front end can emit the two IsNan arguments in either order.
  // The LT comparison, unlike the unordered predicate, is directional.
  const Value* lhs = seq[5]->src1.value;
  const Value* rhs = seq[5]->src2.value;
  const Value* probe0 = seq[0]->src1.value;
  const Value* probe1 = seq[1]->src1.value;
  if (!((probe0 == lhs && probe1 == rhs) ||
        (probe0 == rhs && probe1 == lhs))) {
    return false;
  }
  auto reg = [](const Value* v) {
    return v && v->type == FLOAT64_TYPE && !v->IsConstant() &&
           uint32_t(v->reg.index) < 12;
  };
  auto pair = [](const Instr* i, const Value* x, const Value* y) {
    return (i->src1.value == x && i->src2.value == y) ||
           (i->src1.value == y && i->src2.value == x);
  };
  // A typical branch reads one of the four result bits directly. If a
  // single field also feeds the next guest instruction, materialize that
  // same 0 or 1 in its allocated register. Other uses keep normal lowering.
  const Instr* reader = next;
  if (reader && reader->opcode->num == OPCODE_SOURCE_OFFSET) {
    reader = reader->next;
  }
  const Value* live = nullptr;
  unsigned live_byte = 0;
  auto result = [&](const Instr* def, const Instr* store, const Instr* extra,
                    unsigned byte) {
    if (Local(def, store, extra)) return true;
    if (live || !reader || reader->block != first->block ||
        !Local(def, store, extra, reader) || def->dest->IsConstant() ||
        uint32_t(def->dest->reg.index) >= Emitter::GPR_COUNT) {
      return false;
    }
    live = def->dest;
    live_byte = byte;
    return true;
  };
  constexpr size_t cr = offsetof(ppc::PPCContext, cr0);
  const size_t offset = seq[7]->src1.offset;
  const Value* one = seq[4]->src2.value;
  if (!reg(lhs) || !reg(rhs) || offset - cr >= 32 || (offset - cr) % 4 ||
      !Local(seq[0], seq[2]) || !Local(seq[1], seq[2]) ||
      !result(seq[2], seq[3], seq[4], 3) ||
      !Local(seq[4], seq[6], seq[9], seq[12]) ||
      !pair(seq[2], seq[0]->dest, seq[1]->dest) ||
      seq[3]->src1.offset != offset + 3 || seq[3]->src2.value != seq[2]->dest ||
      seq[4]->src1.value != seq[2]->dest || !one || !one->IsConstant() ||
      one->type != INT8_TYPE || one->constant.u8 != 1) {
    return false;
  }
  for (size_t j = 0; j < 3; ++j) {
    auto cmp = seq[5 + 3 * j];
    auto mask = seq[6 + 3 * j];
    auto store = seq[7 + 3 * j];
    if (!Local(cmp, mask) || !result(mask, store, nullptr, unsigned(j)) ||
        cmp->src1.value != lhs ||
        cmp->src2.value != rhs || !pair(mask, seq[4]->dest, cmp->dest) ||
        store->src1.offset != offset + j || store->src2.value != mask->dest) {
      return false;
    }
  }
  Xbyak::Xmm a, b;
  e.SetupReg(lhs, a);
  e.SetupReg(rhs, b);
  fpu();
  // Preserve denormal exceptions even when the other input is NaN.
  e.vucomisd(a, a);
  e.vucomisd(b, b);
  e.vcomisd(a, b);
  // CR bytes are {LT, GT, EQ, UN}. An unordered COMISD sets CF, ZF and
  // PF together. Test PF last so that UN overrides both LT and EQ.
  e.mov(e.eax, 0x100);
  e.mov(e.edx, 1);
  e.cmovb(e.eax, e.edx);
  e.mov(e.ecx, 0x10000);
  e.cmove(e.eax, e.ecx);
  e.mov(e.edx, 0x1000000);
  e.cmovp(e.eax, e.edx);
  e.mov(e.dword[e.GetContextReg() + offset], e.eax);
  if (live && !reader->flags && !reader->backend_flags &&
      (reader == next || (!next->flags && !next->backend_flags)) &&
      (reader->opcode->num == OPCODE_BRANCH_TRUE ||
       reader->opcode->num == OPCODE_BRANCH_FALSE) &&
      reader->src1.value == live && reader->src2.label) {
    if (reader != next) e.MarkSourceOffset(next);
    const auto target = reader->src2.label->GetIdString();
    e.test(e.eax, 1u << (live_byte * 8));
    if (reader->opcode->num == OPCODE_BRANCH_TRUE) {
      e.jnz(target, e.T_NEAR);
    } else {
      e.jz(target, e.T_NEAR);
    }
    *tail = reader->next;
    return true;
  }
  if (live) {
    Xbyak::Reg32 bit;
    e.SetupReg(live, bit);
    if (!live_byte) {
      e.movzx(bit, e.al);
    } else {
      e.mov(bit, e.eax);
      e.shr(bit, uint8_t(8 * live_byte));
      if (live_byte != 3) e.and_(bit, 1);
    }
  }
  *tail = next;
  return true;
}

}  // namespace float_conditions
}  // namespace x64
}  // namespace backend
}  // namespace cpu
}  // namespace xe
#endif  // XENIA_CPU_BACKEND_X64_X64_FLOAT_CONDITIONS_H_
