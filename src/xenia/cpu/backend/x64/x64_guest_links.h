// Released under the BSD license in LICENSE.
#ifndef XENIA_CPU_BACKEND_X64_X64_GUEST_LINKS_H_
#define XENIA_CPU_BACKEND_X64_X64_GUEST_LINKS_H_

#include <cstddef>
#include <cstdint>

#include "third_party/xbyak/xbyak/xbyak.h"
#include "xenia/cpu/hir/block.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/ppc/ppc_context.h"

namespace xe::cpu::backend::x64::guest_links {
using namespace xe::cpu::hir;

inline bool Call(const Instr* i) {
  switch (i->opcode->num) {
    case OPCODE_CALL:
    case OPCODE_CALL_TRUE:
    case OPCODE_CALL_INDIRECT:
    case OPCODE_CALL_INDIRECT_TRUE:
      return true;
    default:
      return false;
  }
}

inline bool Match(const Instr* set) {
  const Instr* save = set->next;
  if (set->opcode->num != OPCODE_SET_RETURN_ADDRESS || set->flags ||
      set->backend_flags || !set->block || !save || save->prev != set ||
      save->block != set->block || save->flags || save->backend_flags ||
      save->opcode->num != OPCODE_STORE_CONTEXT ||
      save->src1.offset != offsetof(ppc::PPCContext, lr)) return false;
  const Instr* call = save->next;
  if (!call || call->block != set->block || call->prev != save ||
      !Call(call) || call->flags || call->backend_flags) return false;
  const auto* value = set->src1.value;
  const auto* lr = save->src2.value;
  return value && lr && value->type == INT64_TYPE && lr->type == INT64_TYPE &&
         value->IsConstant() && lr->IsConstant() &&
         uint64_t(value->constant.i64) <= UINT32_MAX &&
         value->constant.i64 == lr->constant.i64;
}

// A non-tail call reads the private outgoing link slot. Only omit that
// slot when every possible reader has its own unconditional definition in
// the same basic block. No propagation across labels, branches or calls.
// Tail/return checks still use the incoming link and the original frame.
inline uint32_t Count(const Block* first, bool* no_readers = nullptr) {
  if (no_readers) *no_readers = false;
  uint32_t pairs = 0;
  for (const auto* block = first; block; block = block->next) {
    for (const auto* i = block->instr_head; i; i = i->next) {
      if (i->opcode->num == OPCODE_SET_RETURN_ADDRESS) {
        if (i->block != block || !Match(i)) return 0;
        ++pairs;
        i = i->next->next;
      } else if (Call(i) && !(i->flags & CALL_TAIL)) {
        return 0;
      }
    }
  }
  // Even an entirely leaf function used to clear the outgoing slot. This
  // never affects the incoming caller link, non-local returns or unwinding.
  if (no_readers) *no_readers = first && pairs == 0;
  return pairs;
}

// Store LR on the original side of a conditional call, even when not taken.
// MOV EAX zero-extends guest addresses above 0x7FFFFFFF just like the prior
// I64 constant store. Keep the same scratch register as SET_RETURN_ADDRESS.
template <typename Emitter>
void Save(Emitter& e, uint32_t address) {
  e.mov(e.eax, address);
  e.mov(e.qword[e.GetContextReg() + offsetof(ppc::PPCContext, lr)], e.rax);
}

// A conditional test or a slow resolver can use RCX. Materialize the link
// immediately before the actual call, after those operations, leaving its
// target in RAX unchanged.
template <typename Emitter>
void Pass(Emitter& e, const Instr* call) {
  e.mov(e.ecx, uint32_t(call->prev->src2.value->constant.i64));
}
}  // namespace xe::cpu::backend::x64::guest_links

#endif  // XENIA_CPU_BACKEND_X64_X64_GUEST_LINKS_H_
