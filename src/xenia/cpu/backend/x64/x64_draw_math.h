/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_BACKEND_X64_X64_DRAW_MATH_H_
#define XENIA_CPU_BACKEND_X64_X64_DRAW_MATH_H_

#include <array>
#include <cstdint>

#include "xenia/cpu/backend/x64/x64_condition_branch.h"

namespace xe::cpu::backend::x64::draw_math {

using namespace xe::cpu::hir;

// A comparison may feed the saved CR even when the branch isn't adjacent.
// Keep *every* store, including duplicate writes. No result may have a user
// outside these pairs. Compare operands must be identical across the group.
template <typename Emitter>
bool TryStoreConditions(Emitter& e, const Instr* first, const Instr** after) {
  namespace cb = condition_branch;
  if (!cb::IsCompare(first)) return false;
  const auto* lhs = first->src1.value;
  const auto* rhs = first->src2.value;
  if (!lhs || !rhs || lhs->IsConstant() || lhs->type != rhs->type ||
      (lhs->type != INT32_TYPE && lhs->type != INT64_TYPE) ||
      (lhs->type == INT64_TYPE && rhs->IsConstant() &&
       (rhs->constant.i64 < INT32_MIN || rhs->constant.i64 > INT32_MAX))) {
    return false;
  }
  const Instr* i = first;
  for (unsigned n = 0; n < 3 && cb::IsCompare(i); ++n) {
    const Instr* s = i->next;
    constexpr size_t cr = offsetof(ppc::PPCContext, cr0);
    if (i->block != first->block || i->flags || i->backend_flags ||
        !i->dest || i->dest->type != INT8_TYPE ||
        !cb::SameInput(i->src1.value, lhs) ||
        !cb::SameInput(i->src2.value, rhs) ||
        !s || s->block != first->block || s->opcode->num != OPCODE_STORE_CONTEXT ||
        s->flags || s->backend_flags || s->src1.offset - cr >= 32 ||
        s->src2.value != i->dest || !i->dest->use_head ||
        i->dest->use_head->instr != s || i->dest->use_head->next) {
      break;
    }
    if (!n) {
      if (lhs->type == INT64_TYPE) {
        cb::EmitCompare<Xbyak::Reg64>(e, lhs, rhs);
      } else {
        cb::EmitCompare<Xbyak::Reg32>(e, lhs, rhs);
      }
    }
    cb::EmitStore(e, i->opcode->num, uint32_t(s->src1.offset));
    i = s->next;
  }
  if (i == first) return false;
  *after = i;
  return true;
}

// The x64 allocator assigns XMM4..XMM15 to values. Track only sequences
// known to leave each other allocated XMM intact. Do not change HIR, spill
// decisions, source offsets, context stores or guest address accesses.
class Vectors {
 public:
  void Clear() {
    if (active_) {
      saved_.fill({});
      active_ = false;
    }
  }

  template <typename Emitter>
  bool TryEmit(Emitter& e, const Instr* i, const Instr** after) {
    static_assert(Emitter::XMM_COUNT == 12);
    if (i->flags || i->backend_flags) return false;
    if (i->opcode->num == OPCODE_EXTRACT) {
      const auto* splat = Splat(i);
      if (!splat || !Reg(i->src1.value)) return false;
      Xbyak::Xmm src, dest;
      e.SetupReg(i->src1.value, src);
      e.SetupReg(splat->dest, dest);
      e.vpshufd(dest, src, uint8_t(i->src2.value->constant.u8 * 0x55));
      saved_[splat->dest->reg.index] = {};
      *after = splat->next;
      return true;
    }
    if (i->opcode->num != OPCODE_LOAD_CONTEXT || !IsVectorSlot(i) ||
        !Reg(i->dest)) return false;
    const auto key = uint32_t(i->src1.offset);
    const Value* previous = nullptr;
    if (active_) {
      for (const auto& slot : saved_) {
        if (slot.offset == key) {
          previous = slot.value;
          break;
        }
      }
    }
    // vspltw: instead of going through a scalar GPR, use one AVX1 operation.
    const auto* extract = i->next;
    if (extract && extract->block == i->block &&
        extract->opcode->num == OPCODE_EXTRACT &&
        extract->src1.value == i->dest && OnlyUse(i->dest, extract)) {
      if (const auto* splat = Splat(extract)) {
        const uint32_t lane = extract->src2.value->constant.u8;
        Xbyak::Xmm dest;
        e.SetupReg(splat->dest, dest);
        if (previous) {
          Xbyak::Xmm src;
          e.SetupReg(previous, src);
          e.vpshufd(dest, src, uint8_t(lane * 0x55));
        } else {
          e.vbroadcastss(dest, e.dword[e.GetContextReg() + key + 4 * lane]);
        }
        saved_[splat->dest->reg.index] = {};
        *after = splat->next;
        return true;
      }
    }
    if (!previous) return false;
    if (previous->reg.index != i->dest->reg.index) {
      Xbyak::Xmm src, dest;
      e.SetupReg(previous, src);
      e.SetupReg(i->dest, dest);
      e.vmovaps(dest, src);
    }
    Track(i, i->next);
    *after = i->next;
    return true;
  }

  // Only record operations actually emitted by the stock selector. Stop
  // across instructions with fused tails, calls, spills and unknown effects.
  void Track(const Instr* i, const Instr* after) {
    if (after != i->next || i->flags || i->backend_flags) {
      Clear();
      return;
    }
    switch (i->opcode->num) {
      case OPCODE_SOURCE_OFFSET:
        return;  // source instrumentation is disabled by the caller
      case OPCODE_LOAD_CONTEXT:
        if (IsVectorSlot(i) && Reg(i->dest)) {
          saved_[i->dest->reg.index] = {uint32_t(i->src1.offset), i->dest};
          active_ = true;
          return;
        }
        break;
      case OPCODE_STORE_CONTEXT:
        if (IsVectorSlot(i) && Reg(i->src2.value)) {
          const auto key = uint32_t(i->src1.offset);
          for (auto& slot : saved_) {
            if (slot.offset == key) slot = {};
          }
          const auto* v = i->src2.value;
          saved_[v->reg.index] = {key, v};
          active_ = true;
          return;
        }
        break;
      case OPCODE_ADD:
      case OPCODE_SUB:
      case OPCODE_MUL:
      case OPCODE_MUL_ADD:
        if (Reg(i->dest) && Reg(i->src1.value) && Reg(i->src2.value) &&
            (i->opcode->num != OPCODE_MUL_ADD || Reg(i->src3.value))) {
          // These AVX sequences write only their destination and scratch
          // registers XMM0..3. Preserve all other mappings.
          saved_[i->dest->reg.index] = {};
          return;
        }
        break;
      default:
        break;
    }
    Clear();
  }

 private:
  static bool Reg(const Value* v) {
    return v && v->type == VEC128_TYPE && !v->IsConstant() &&
           uint32_t(v->reg.index) < 12;
  }
  static bool IsVectorSlot(const Instr* i) {
    constexpr auto start = offsetof(ppc::PPCContext, v);
    static_assert(start && !(start & 15));
    return i->src1.offset - start < sizeof(ppc::PPCContext::v) &&
           !(i->src1.offset & 15);
  }
  static bool OnlyUse(const Value* v, const Instr* at) {
    return v && v->use_head && v->use_head->instr == at && !v->use_head->next;
  }
  static const Instr* Splat(const Instr* x) {
    const auto* s = x->next;
    if (!s || s->block != x->block || s->opcode->num != OPCODE_SPLAT ||
        x->flags || x->backend_flags || s->flags || s->backend_flags ||
        !Reg(s->dest) || !x->dest || x->dest->type != INT32_TYPE ||
        s->src1.value != x->dest || !OnlyUse(x->dest, s) ||
        !x->src2.value || x->src2.value->type != INT8_TYPE ||
        !x->src2.value->IsConstant() || x->src2.value->constant.u8 >= 4) {
      return nullptr;
    }
    return s;
  }
  struct Slot {
    uint32_t offset = 0;
    const Value* value = nullptr;
  };
  std::array<Slot, 12> saved_{};
  bool active_ = false;
};
}  // namespace xe::cpu::backend::x64::draw_math

#endif  // XENIA_CPU_BACKEND_X64_X64_DRAW_MATH_H_
