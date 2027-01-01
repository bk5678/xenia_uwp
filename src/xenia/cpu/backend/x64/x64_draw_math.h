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
#include "xenia/cpu/hir/block.h"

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
// decisions, source offsets or guest address accesses. The accumulator
// path may omit an unobservable intermediate context store in full mode.
// Scratch XMM0 belongs to the emitter, outside the allocated VRs. A hint
// may be used only at the exact next arithmetic input after an ordinary
// full VR write and its source marker in this block. No intervening call,
// branch, partial write, spill, instrumentation or guest memory operation.
struct AdjacentInput {
  // This is a profitability check, not a substitute for the exact adjacent
  // use test. A short block or clobbering the shared input can erase the
  // benefit of keeping XMM0 live. Inspect a block only on its first match.
  bool Stable(const Block* block, uint32_t offset) {
    constexpr size_t start = offsetof(ppc::PPCContext, v);
    static_assert(sizeof(ppc::PPCContext::v) == 128 * 16);
    if (!block || offset - start >= 128 * 16 || (offset & 15)) return false;
    if (block != examined) {
      written.fill(0);
      examined = block;
      sources = 0;
      for (const auto* i = block->instr_head; i; i = i->next) {
        if (i->opcode->num == OPCODE_SOURCE_OFFSET) ++sources;
        if (i->opcode->num != OPCODE_STORE_CONTEXT) continue;
        const auto slot = (i->src1.offset - start) / 16;
        if (slot < 128) written[slot / 64] |= uint64_t(1) << (slot & 63);
      }
    }
    const auto slot = (offset - start) / 16;
    return sources >= 5 &&
           !(written[slot / 64] & (uint64_t(1) << (slot & 63)));
  }
  const Block* examined = nullptr;
  std::array<uint64_t, 2> written{};
  uint32_t sources = 0;
  const Instr* expected = nullptr;
  uint32_t slot = 0;
  uint32_t reused = 0;
};

class Vectors {
 public:
  void Clear() {
    if (active_) {
      saved_.fill({});
      active_ = false;
    }
  }

  // PPC vector accumulators frequently write the result and then immediately
  // read it back for the next multiply or add. Elide the first store only
  // when the entire operation and the replacing store are already known.
  // The next STORE_CONTEXT is left for the regular emitter or another match.
  // No memory access except whole VR slots, branches, calls, debug hooks,
  // additional consumers of the loads or cross-block forwarding.
  template <typename Emitter, typename Prepare>
  bool TryAccumulator(Emitter& e, const Instr* store, const Instr** after,
                      Prepare prepare) {
    if (store->opcode->num != OPCODE_STORE_CONTEXT || store->flags ||
        store->backend_flags || !IsVectorSlot(store) ||
        !Reg(store->src2.value)) {
      return false;
    }
    const auto* begin = store->next;
    const Instr* marker = nullptr;
    if (begin && begin->opcode->num == OPCODE_SOURCE_OFFSET) {
      if (begin->block != store->block || begin->flags || begin->backend_flags) {
        return false;
      }
      marker = begin;
      begin = begin->next;
    }
    const Instr* op = begin;
    bool reads_previous = false;
    unsigned loads = 0;
    while (op && op->opcode->num == OPCODE_LOAD_CONTEXT && loads < 3) {
      reads_previous |= op->src1.offset == store->src1.offset;
      ++loads;
      op = op->next;
    }
    if (!reads_previous || loads < 2 || !op || op->block != store->block ||
        !begin || begin->block != store->block) {
      return false;
    }
    const auto* next_store = op->next;
    if (!next_store || next_store->block != store->block ||
        next_store->opcode->num != OPCODE_STORE_CONTEXT ||
        next_store->flags || next_store->backend_flags ||
        next_store->src1.offset != store->src1.offset ||
        next_store->src2.value != op->dest) {
      return false;
    }

    // Keep the actual tracker untouched until the arithmetic matcher has
    // validated every operand, use, type and source slot. Track invalidates
    // every old alias of this slot, even if the result reuses a source XMM.
    Vectors candidate = *this;
    candidate.Track(store, store->next);
    if (!candidate.TryArithmetic(e, begin, after, [&](bool mul_add) {
          return prepare(mul_add, marker);
        })) {
      return false;
    }
    *this = candidate;
    return true;
  }

  // Fold complete VR reads immediately followed by one arithmetic operation.
  // Operands are mapped by use, not by load order. The PPC frontend may
  // evaluate its arguments in either order. Never consume an external user.
  template <typename Emitter, typename Prepare>
  bool TryArithmetic(Emitter& e, const Instr* first, const Instr** after,
                     Prepare prepare, AdjacentInput* input = nullptr) {
    if (first->opcode->num != OPCODE_LOAD_CONTEXT) return false;
    const Instr* op = first;
    const Instr* loads[3];
    unsigned count = 0;
    while (op && count < 3 && op->opcode->num == OPCODE_LOAD_CONTEXT) {
      if (op->flags || op->backend_flags || op->block != first->block ||
          !IsVectorSlot(op) || !Reg(op->dest)) {
        return false;
      }
      loads[count++] = op;
      op = op->next;
    }
    if (count < 2 || !op || op->block != first->block || op->backend_flags ||
        !Reg(op->dest)) {
      return false;
    }
    const auto code = op->opcode->num;
    const bool packed = code == OPCODE_VECTOR_ADD || code == OPCODE_VECTOR_SUB;
    if (packed ? op->flags != FLOAT32_TYPE : op->flags != 0) return false;
    if (count == 3 ? code != OPCODE_MUL_ADD
                   : (!packed && code != OPCODE_ADD && code != OPCODE_SUB &&
                      code != OPCODE_MUL)) {
      return false;
    }

    const Value* args[3] = {op->src1.value, op->src2.value,
                            count == 3 ? op->src3.value : nullptr};
    uint32_t keys[3] = {};
    const Value* reuse[3] = {};
    for (unsigned j = 0; j < count; ++j) {
      const auto* load = loads[j];
      if (!OnlyUse(load->dest, op)) return false;
      unsigned pos = 0;
      while (pos < count && args[pos] != load->dest) ++pos;
      if (pos == count || keys[pos]) return false;
      const uint32_t key = uint32_t(load->src1.offset);
      keys[pos] = key;
      if (active_) {
        for (const auto& slot : saved_) {
          if (slot.offset == key) {
            reuse[pos] = slot.value;
            break;
          }
        }
      }
    }

    // Preserve operand order and separate multiply/add rounding. CPUs
    // with FMA keep their existing fused sequence. Only XMM0, XMM3 and
    // the destination can be modified.
    static_assert(Emitter::XMM_COUNT == 12);
    if (!prepare(count == 3)) return false;
    const auto base = e.GetContextReg();
    // The right-hand side remains in the same position. Swapping the
    // operands could change NaN payloads, even in a multiply or add.
    Xbyak::Xmm a = e.xmm0;
    if (reuse[0]) {
      e.SetupReg(reuse[0], a);
    } else if (input && input->expected == first && input->slot == keys[0]) {
      ++input->reused;
    } else {
      e.vmovaps(a, e.ptr[base + keys[0]]);
    }
    if (input) {
      input->expected = nullptr;
      const auto* s = op->next;
      if (!reuse[0] && s && s->block == op->block &&
          s->opcode->num == OPCODE_STORE_CONTEXT && !s->flags &&
          !s->backend_flags && s->src2.value == op->dest && IsVectorSlot(s) &&
          s->src1.offset != keys[0]) {
        const auto* marker = s->next;
        if (marker && marker->block == op->block &&
            marker->opcode->num == OPCODE_SOURCE_OFFSET && !marker->flags &&
            !marker->backend_flags && marker->next &&
            marker->next->block == op->block &&
            marker->next->opcode->num == OPCODE_LOAD_CONTEXT &&
            input->Stable(op->block, keys[0])) {
          input->expected = marker->next;
          input->slot = keys[0];
        }
      }
    }
    auto use = [&](unsigned j, auto emit) {
      if (reuse[j]) {
        Xbyak::Xmm reg;
        e.SetupReg(reuse[j], reg);
        emit(reg);
      } else {
        emit(e.ptr[base + keys[j]]);
      }
    };
    Xbyak::Xmm dest;
    e.SetupReg(op->dest, dest);
    use(1, [&](const auto& b) {
      if (count == 3) {
        e.vmulps(e.xmm3, a, b);
      } else if (code == OPCODE_MUL) {
        e.vmulps(dest, a, b);
      } else if (code == OPCODE_SUB || code == OPCODE_VECTOR_SUB) {
        e.vsubps(dest, a, b);
      } else {
        e.vaddps(dest, a, b);
      }
    });
    if (count == 3) {
      use(2, [&](const auto& c) { e.vaddps(dest, e.xmm3, c); });
    }
    saved_[op->dest->reg.index] = {};
    *after = op->next;
    return true;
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
    // Plain GPR housekeeping doesn't affect the saved VR bytes or XMM
    // allocation. Exclude guest loads, guest stores and all unknown effects.
    const auto code = i->opcode->num;
    if (!i->backend_flags && after == i->next) {
      if (!i->flags) {
        if (code == OPCODE_LOAD_CONTEXT || code == OPCODE_STORE_CONTEXT) {
          const auto* v = code == OPCODE_LOAD_CONTEXT ? i->dest : i->src2.value;
          constexpr size_t gpr = offsetof(ppc::PPCContext, r);
          if (v && v->type == INT64_TYPE &&
              i->src1.offset - gpr < sizeof(ppc::PPCContext::r) &&
              !(i->src1.offset & 7)) {
            return;
          }
        }
        switch (code) {
          case OPCODE_ADD:
          case OPCODE_SUB:
          case OPCODE_AND:
          case OPCODE_OR:
          case OPCODE_XOR:
          case OPCODE_TRUNCATE:
          case OPCODE_ZERO_EXTEND:
          case OPCODE_SIGN_EXTEND:
            if (i->dest && (i->dest->type == INT64_TYPE ||
                            i->dest->type == INT32_TYPE)) {
              return;
            }
            break;
          default:
            break;
        }
      }
      if ((code == OPCODE_VECTOR_ADD || code == OPCODE_VECTOR_SUB) &&
          i->flags == FLOAT32_TYPE && Reg(i->dest) && Reg(i->src1.value) &&
          Reg(i->src2.value)) {
        saved_[i->dest->reg.index] = {};
        return;
      }
    }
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
