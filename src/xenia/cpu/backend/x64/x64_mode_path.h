// Released under the BSD license in LICENSE.
#ifndef XENIA_CPU_BACKEND_X64_X64_MODE_PATH_H_
#define XENIA_CPU_BACKEND_X64_X64_MODE_PATH_H_

#include <array>
#include <cstdint>

#include "third_party/xbyak/xbyak/xbyak.h"
#include "xenia/cpu/hir/block.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/hir/label.h"

namespace xe::cpu::backend::x64::mode_path {
using namespace xe::cpu::hir;

// Finalization removes fallthrough jumps. The earlier control-flow edges
// can also be stale after block merges. Count the actual named targets in
// the remaining HIR. Record the known mode at each emitted jump, including
// fused compares in the middle of a block. A join can retain a mode only
// when EVERY edge is accounted for and agrees with linear execution.
// A back edge, unknown mode, missed selection or conflicting mode refuses
// reuse. No optimizer assumptions are needed about the branch outcome.
class Targets {
 public:
  static constexpr uint32_t kLimit = 256;

  bool allowed() const { return valid_; }

  void Analyze(const Block* first) {
    valid_ = false;
    if (!first) return;
    uint32_t count = 0;
    for (auto* b = first; b; b = b->next) {
      if (count == kLimit || b->ordinal != count) return;
      entries_[count++] = {};
    }
    // Fast guards in functions mixing scalar and vector operands were
    // sensitive to branch history and code layout on native x64. Preserve
    // the original mode handling for the entire function in this case.
    // Inspect typed sources too, including constants and compare inputs.
    // This is a profitability filter, not a proof about the dynamic mode.
    bool scalar = false, vector = false;
    auto mark = [&](const Value* value) {
      if (!value) return;
      scalar |= value->type == FLOAT32_TYPE || value->type == FLOAT64_TYPE;
      vector |= value->type == VEC128_TYPE;
    };
    for (auto* b = first; b; b = b->next) {
      for (auto* i = b->instr_head; i; i = i->next) {
        mark(i->dest);
        i->VisitValueOperands([&](const Value* v, uint32_t) { mark(v); });
        if (scalar && vector) return;
        const Label* target;
        switch (i->opcode->num) {
          case OPCODE_SET_ROUNDING_MODE:
          case OPCODE_SET_NJM:
            return;
          case OPCODE_BRANCH:
            target = i->src1.label;
            break;
          case OPCODE_BRANCH_TRUE:
          case OPCODE_BRANCH_FALSE:
            target = i->src2.label;
            break;
          default:
            continue;
        }
        if (!target || !target->block || target->block->ordinal >= count ||
            i->block != b) return;
        auto& entry = entries_[target->block->ordinal];
        if (entry.pending == UINT16_MAX) return;
        ++entry.pending;
        // An unconditional exit may be followed by unreachable code.
        // Require a conditional forward edge to every approved join.
        if (i->opcode->num == OPCODE_BRANCH ||
            target->block->ordinal <= b->ordinal) entry.conflict = true;
      }
    }
    valid_ = true;
  }

  // Mode zero is Unknown. Each call comes from a selected conditional
  // branch, after any comparison has updated the emitter's known mode.
  void Branch(const Instr* i, unsigned mode) {
    if (!valid_ || !i ||
        (i->opcode->num != OPCODE_BRANCH_TRUE &&
         i->opcode->num != OPCODE_BRANCH_FALSE)) return;
    auto& entry = entries_[i->src2.label->block->ordinal];
    if (!entry.pending || !mode || mode > 2 ||
        (entry.mode && entry.mode != mode)) entry.conflict = true;
    else {
      --entry.pending;
      entry.mode = uint8_t(mode);
    }
  }

  bool Agrees(const Block* b, unsigned mode) const {
    if (!valid_ || !b || !b->prev || b->ordinal >= kLimit || !mode) return false;
    const auto& entry = entries_[b->ordinal];
    return !entry.conflict && !entry.pending && entry.mode == mode;
  }

 private:
  struct Entry {
    uint16_t pending;
    uint8_t mode;
    bool conflict;
  };
  std::array<Entry, kLimit> entries_;
  bool valid_ = false;
};

// The mode is the low bit of this guest thread's backend flags. Test just
// that byte and branch on ZF. Retain the full-width flag update and
// MXCSR reload on the cold side. The guest never sees host
// flags from the mode guard. Emit before the consuming FP instruction.
template <bool to_fpu, typename Emitter>
void BranchIfDifferent(Emitter& e, Xbyak::Address flags, Xbyak::Label& slow) {
  flags.setBit(8);
  e.test(flags, 1);
  if (to_fpu) {
    e.jnz(slow, Xbyak::CodeGenerator::T_NEAR);
  } else {
    e.jz(slow, Xbyak::CodeGenerator::T_NEAR);
  }
}
// Bit zero is private to this guest thread. The transition is already
// established so the carry result of BTS/BTR is unused. Preserve the
// remaining 31 bits, including reservation and exception state.
template <bool to_fpu, typename Emitter>
void Set(Emitter& e, const Xbyak::Address& flags) {
  if constexpr (to_fpu) e.and_(flags, ~uint32_t(1));
  else e.or_(flags, 1);
}

// The preceding linear block used the other mode. This is only a layout
// hint. A different predecessor may enter this code with either mode, so
// always test live flags. A real change can fall through without a trip to
// the cold tail. Do not reload on a match (would clear sticky exceptions).
template <bool to_fpu, typename Emitter, typename Load>
void LikelyChange(Emitter& e, Xbyak::Address flags, Load load) {
  Xbyak::Label ready;
  auto low = flags;
  low.setBit(8);
  e.test(low, 1);
  if constexpr (to_fpu) e.jz(ready, Xbyak::CodeGenerator::T_SHORT);
  else e.jnz(ready, Xbyak::CodeGenerator::T_SHORT);
  Set<to_fpu>(e, flags);
  load();
  e.L(ready);
}
}  // namespace xe::cpu::backend::x64::mode_path
#endif  // XENIA_CPU_BACKEND_X64_X64_MODE_PATH_H_
