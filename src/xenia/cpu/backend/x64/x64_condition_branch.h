/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_BACKEND_X64_X64_CONDITION_BRANCH_H_
#define XENIA_CPU_BACKEND_X64_X64_CONDITION_BRANCH_H_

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
namespace condition_branch {

using namespace xe::cpu::hir;

// An ordinary integer PPC comparison produces up to three byte stores to
// the condition register. When a following branch is the only other reader,
// the host flags can feed all the stores and both branch polarities directly.
// Reject spills, other users, non-identical inputs and any flag clobber.
struct Group {
  const Instr* predicates[3] = {};
  const Instr* stores[3] = {};
  size_t count = 0;
  const Instr* source = nullptr;
  const Instr* branch = nullptr;
  Opcode condition = OPCODE_NOP;
};

inline bool IsCompare(const Instr* i) {
  return i && i->opcode->num >= OPCODE_COMPARE_EQ &&
         i->opcode->num <= OPCODE_COMPARE_UGE;
}

inline bool SameInput(const Value* v, const Value* expected) {
  if (v == expected) {
    return true;
  }
  if (v->type != expected->type || !v->IsConstant() ||
      !expected->IsConstant()) {
    return false;
  }
  return v->type == INT32_TYPE ? v->constant.u32 == expected->constant.u32
                               : v->constant.u64 == expected->constant.u64;
}

// PPCHIRBuilder emits SOURCE_OFFSET and CONTEXT_BARRIER for kSync
// instructions, including bcx. After allocation the latter emits no x64
// code. Keep the guest source map and all CR stores. Only accept this exact
// pair inside one block without annotations, tracing, spills or extra work.
inline const Instr* ReadBranch(const Instr* i, const Instr* first,
                               const Instr*& source) {
  source = nullptr;
  if (i && i->opcode->num == OPCODE_SOURCE_OFFSET) {
    if (i->block != first->block || i->flags || i->backend_flags) return nullptr;
    source = i;
    i = i->next;
    if (i && i->opcode->num == OPCODE_CONTEXT_BARRIER) {
      if (i->block != first->block || i->flags || i->backend_flags || i->dest) {
        return nullptr;
      }
      i = i->next;
      if (!i || i->flags || (i->opcode->num != OPCODE_BRANCH_TRUE &&
                             i->opcode->num != OPCODE_BRANCH_FALSE)) {
        return nullptr;
      }
    }
  }
  return i;
}

inline bool Match(const Instr* first, Group& group) {
  if (!IsCompare(first)) {
    return false;
  }
  const Value* left = first->src1.value;
  const Value* right = first->src2.value;
  if (left->IsConstant() || left->type != right->type ||
      (left->type != INT32_TYPE && left->type != INT64_TYPE)) {
    return false;
  }
  if (left->type == INT64_TYPE && right->IsConstant() &&
      (right->constant.i64 < INT32_MIN || right->constant.i64 > INT32_MAX)) {
    return false;
  }
  const Instr* i = first;
  while (IsCompare(i) && group.count < 3) {
    if (i->block != first->block || i->backend_flags || i->flags || !i->dest ||
        i->dest->type != INT8_TYPE || !SameInput(i->src1.value, left) ||
        !SameInput(i->src2.value, right)) {
      return false;
    }
    const size_t index = group.count++;
    group.predicates[index] = i;
    i = i->next;
    if (i && i->opcode->num == OPCODE_STORE_CONTEXT) {
      constexpr size_t start = offsetof(ppc::PPCContext, cr0);
      if (i->block != first->block || i->backend_flags || i->flags ||
          i->src1.offset - start >= 32 ||
          i->src2.value != group.predicates[index]->dest) {
        return false;
      }
      group.stores[index] = i;
      i = i->next;
    }
  }
  i = ReadBranch(i, first, group.source);
  if (!i || i->backend_flags || i->block != first->block ||
      (i->opcode->num != OPCODE_BRANCH_TRUE &&
       i->opcode->num != OPCODE_BRANCH_FALSE) ||
      !i->src2.label) {
    return false;
  }
  group.branch = i;
  for (size_t j = 0; j < group.count; ++j) {
    const Instr* predicate = group.predicates[j];
    const bool tested = i->src1.value == predicate->dest;
    if (tested) {
      group.condition = predicate->opcode->num;
    }
    if (!tested && !group.stores[j]) {
      return false;
    }
    bool saw_test = false, saw_store = false;
    for (auto* use = predicate->dest->use_head; use; use = use->next) {
      if (tested && use->instr == i && !saw_test) {
        saw_test = true;
      } else if (group.stores[j] && use->instr == group.stores[j] &&
                 !saw_store) {
        saw_store = true;
      } else {
        return false;
      }
    }
    if (saw_test != tested || saw_store != (group.stores[j] != nullptr)) {
      return false;
    }
  }
  return group.condition != OPCODE_NOP;
}

template <typename Reg, typename Emitter>
void EmitCompare(Emitter& e, const Value* left, const Value* right) {
  Reg lhs;
  e.SetupReg(left, lhs);
  if (!right->IsConstant()) {
    Reg rhs;
    e.SetupReg(right, rhs);
    e.cmp(lhs, rhs);
  } else if (!right->constant.u32) {
    e.test(lhs, lhs);
  } else {
    e.cmp(lhs, right->constant.u32);
  }
}

template <typename Emitter>
void EmitStore(Emitter& e, Opcode op, uint32_t offset) {
  const auto dest = e.byte[e.GetContextReg() + offset];
  switch (op) {
    case OPCODE_COMPARE_EQ:
      e.sete(dest);
      break;
    case OPCODE_COMPARE_NE:
      e.setne(dest);
      break;
    case OPCODE_COMPARE_SLT:
      e.setl(dest);
      break;
    case OPCODE_COMPARE_SLE:
      e.setle(dest);
      break;
    case OPCODE_COMPARE_SGT:
      e.setg(dest);
      break;
    case OPCODE_COMPARE_SGE:
      e.setge(dest);
      break;
    case OPCODE_COMPARE_ULT:
      e.setb(dest);
      break;
    case OPCODE_COMPARE_ULE:
      e.setbe(dest);
      break;
    case OPCODE_COMPARE_UGT:
      e.seta(dest);
      break;
    case OPCODE_COMPARE_UGE:
      e.setae(dest);
      break;
    default:
      break;
  }
}

template <typename Emitter>
void EmitJump(Emitter& e, const Group& group) {
  const bool invert = group.branch->opcode->num == OPCODE_BRANCH_FALSE;
  const auto target = group.branch->src2.label->GetIdString();
  switch (group.condition) {
    case OPCODE_COMPARE_EQ:
      invert ? e.jne(target, e.T_NEAR) : e.je(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_NE:
      invert ? e.je(target, e.T_NEAR) : e.jne(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_SLT:
      invert ? e.jge(target, e.T_NEAR) : e.jl(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_SLE:
      invert ? e.jg(target, e.T_NEAR) : e.jle(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_SGT:
      invert ? e.jle(target, e.T_NEAR) : e.jg(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_SGE:
      invert ? e.jl(target, e.T_NEAR) : e.jge(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_ULT:
      invert ? e.jae(target, e.T_NEAR) : e.jb(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_ULE:
      invert ? e.ja(target, e.T_NEAR) : e.jbe(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_UGT:
      invert ? e.jbe(target, e.T_NEAR) : e.ja(target, e.T_NEAR);
      break;
    case OPCODE_COMPARE_UGE:
      invert ? e.jb(target, e.T_NEAR) : e.jae(target, e.T_NEAR);
      break;
    default:
      break;
  }
}

template <typename Emitter>
bool TryEmit(Emitter& e, const Instr* first, const Instr** after) {
  Group group;
  if (!Match(first, group)) {
    return false;
  }
  if (first->src1.value->type == INT64_TYPE) {
    EmitCompare<Xbyak::Reg64>(e, first->src1.value, first->src2.value);
  } else {
    EmitCompare<Xbyak::Reg32>(e, first->src1.value, first->src2.value);
  }
  for (size_t j = 0; j < group.count; ++j) {
    if (group.stores[j]) {
      EmitStore(e, group.predicates[j]->opcode->num,
                static_cast<uint32_t>(group.stores[j]->src1.offset));
    }
  }
  if (group.source) {
    e.MarkSourceOffset(group.source);
  }
  EmitJump(e, group);
  *after = group.branch->next;
  return true;
}

}  // namespace condition_branch
}  // namespace x64
}  // namespace backend
}  // namespace cpu
}  // namespace xe
#endif  // XENIA_CPU_BACKEND_X64_X64_CONDITION_BRANCH_H_
