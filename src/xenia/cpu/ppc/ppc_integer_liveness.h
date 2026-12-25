/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_PPC_PPC_INTEGER_LIVENESS_H_
#define XENIA_CPU_PPC_PPC_INTEGER_LIVENESS_H_

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include "xenia/cpu/hir/block.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/hir/label.h"
#include "xenia/cpu/ppc/ppc_context.h"

namespace xe {
namespace cpu {
namespace ppc {
namespace integer_liveness {

using namespace xe::cpu::hir;

// One bit per CR byte, followed by one bit per 64-bit GPR. A set bit
// requires an overwrite on every continuation before the next observer.
inline uint64_t Slot(uint64_t offset, TypeName type) {
  const uint64_t cr = offset - offsetof(PPCContext, cr0);
  if (cr < 32 && type == INT8_TYPE) {
    return uint64_t(1) << cr;
  }
  const uint64_t gpr = offset - offsetof(PPCContext, r);
  if (gpr < 256 && !(gpr & 7) && type == INT64_TYPE) {
    return uint64_t(1) << (32 + gpr / 8);
  }
  return 0;
}

// Removing a final use lets DCE remove the entire producer chain. Never
// allow that to discard a memory read (including MMIO), call or flag effect.
inline bool Pure(const Value* value, unsigned depth = 5) {
  if (!value || !IsScalarIntegralType(value->type)) {
    return false;
  }
  if (value->IsConstant()) {
    return true;
  }
  const Instr* def = value->def;
  if (!depth || !def || def->flags) {
    return false;
  }
  switch (def->opcode->num) {
    case OPCODE_LOAD_CONTEXT:
      return true;
    case OPCODE_ASSIGN:
    case OPCODE_ZERO_EXTEND:
    case OPCODE_SIGN_EXTEND:
    case OPCODE_TRUNCATE:
    case OPCODE_NOT:
    case OPCODE_BYTE_SWAP:
    case OPCODE_CNTLZ:
      return Pure(def->src1.value, depth - 1);
    case OPCODE_ADD:
    case OPCODE_SUB:
    case OPCODE_AND:
    case OPCODE_OR:
    case OPCODE_XOR:
    case OPCODE_SHL:
    case OPCODE_SHR:
    case OPCODE_SHA:
    case OPCODE_ROTATE_LEFT:
    case OPCODE_COMPARE_EQ:
    case OPCODE_COMPARE_NE:
    case OPCODE_COMPARE_SLT:
    case OPCODE_COMPARE_SLE:
    case OPCODE_COMPARE_SGT:
    case OPCODE_COMPARE_SGE:
    case OPCODE_COMPARE_ULT:
    case OPCODE_COMPARE_ULE:
    case OPCODE_COMPARE_UGT:
    case OPCODE_COMPARE_UGE:
      return Pure(def->src1.value, depth - 1) &&
             Pure(def->src2.value, depth - 1);
    default:
      return false;
  }
}

using Masks = std::unordered_map<const Block*, uint64_t>;

inline uint64_t Target(const Masks& masks, const Label* label) {
  if (!label) {
    return 0;
  }
  auto it = masks.find(label->block);
  return it != masks.end() ? it->second : 0;
}

template <typename Discard>
uint64_t Scan(const Block* block, const Masks& masks, bool commit,
              const Discard& discard) {
  uint64_t mask = 0;
  for (Instr* i = block->instr_tail; i;) {
    Instr* prev = i->prev;
    switch (i->opcode->num) {
      case OPCODE_BRANCH:
        mask = Target(masks, i->src1.label);
        break;
      case OPCODE_BRANCH_TRUE:
      case OPCODE_BRANCH_FALSE:
        mask &= Target(masks, i->src2.label);
        break;
      case OPCODE_LOAD_CONTEXT: {
        const uint64_t slot = Slot(i->src1.offset, i->dest->type);
        // Any unrecognized width or overlapping access is conservative.
        if (slot) {
          mask &= ~slot;
        } else if (i->src1.offset < offsetof(PPCContext, ctr)) {
          mask = 0;
        }
        break;
      }
      case OPCODE_STORE_CONTEXT: {
        const uint64_t slot = Slot(i->src1.offset, i->src2.value->type);
        if (commit && (slot & mask) && !i->flags && Pure(i->src2.value)) {
          discard(i);
        }
        mask |= slot;
        break;
      }
      case OPCODE_CONTEXT_BARRIER:
      case OPCODE_DELAY_EXECUTION:
      case OPCODE_RESERVED_LOAD:
      case OPCODE_RESERVED_STORE:
      case OPCODE_ATOMIC_COMPARE_EXCHANGE:
      case OPCODE_LOAD_CLOCK:
        mask = 0;
        break;
      default:
        if (i->opcode->flags &
            (OPCODE_FLAG_VOLATILE | OPCODE_FLAG_BRANCH | OPCODE_FLAG_MEMORY)) {
          mask = 0;
        }
        break;
    }
    i = prev;
  }
  return mask;
}

template <typename Discard>
void Run(Block* last, const Discard& discard) {
  if (!last || !last->prev) {
    return;
  }
  Masks masks;
  // Start with no proofs. A short bound limits compiler work even on
  // unstructured loops. Unresolved edges simply retain all their stores.
  for (int pass = 0; pass < 3; ++pass) {
    bool changed = false;
    for (Block* block = last; block; block = block->prev) {
      const uint64_t entry = Scan(block, masks, false, discard);
      uint64_t& previous = masks[block];
      if (entry != previous) {
        previous = entry;
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }
  for (Block* block = last; block; block = block->prev) {
    Scan(block, masks, true, discard);
  }
}

}  // namespace integer_liveness
}  // namespace ppc
}  // namespace cpu
}  // namespace xe
#endif  // XENIA_CPU_PPC_PPC_INTEGER_LIVENESS_H_
