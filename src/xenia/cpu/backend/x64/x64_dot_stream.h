/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_BACKEND_X64_X64_DOT_STREAM_H_
#define XENIA_CPU_BACKEND_X64_X64_DOT_STREAM_H_

#include <cstddef>
#include <cstdint>

#include "xenia/cpu/backend/x64/x64_word_access.h"

namespace xe::cpu::backend::x64::dot_stream {
using namespace xe::cpu::hir;

struct Product {
  const Instr* marker;
  const Value* result;
  uint32_t left, right, target;
  bool xyz;

  bool Uses(uint32_t slot) const { return slot == left || slot == right; }
};

// A run is a sequence of isolated register-only VMX operations. XMM4..15
// belong to the allocator; YMM0..3 are scratch. Reuse only within the
// recognized run. The result handler leaves YMM0 alone on every path.
struct Run {
  static constexpr unsigned kMax = 8;
  Product items[kMax];
  const Instr* after;
  unsigned count;

  static bool Vector(const Value* value) {
    return value && value->type == VEC128_TYPE && !value->IsConstant() &&
           uint32_t(value->reg.index) < 12;
  }
  static bool Slot(const Instr* i) {
    const auto offset = i->src1.offset - offsetof(ppc::PPCContext, v);
    return !(offset & 15) && offset < sizeof(ppc::PPCContext::v);
  }
  static bool Clean(const Instr* i, const Instr* first) {
    return i && i->block == first->block && !i->flags && !i->backend_flags;
  }
  bool Plan(const Instr* first) {
    count = 0;
    const Instr* marker = nullptr;
    const Instr* a = first;
    bool reusable = false;
    while (count < kMax && Clean(a, first) &&
           a->opcode->num == OPCODE_LOAD_CONTEXT && Vector(a->dest) && Slot(a)) {
      const Instr* b = a->next;
      if (!Clean(b, first) || b->opcode->num != OPCODE_LOAD_CONTEXT ||
          !Vector(b->dest) || a->dest == b->dest || !Slot(b)) break;
      const Instr* op = b->next;
      if (!Clean(op, first) || (op->opcode->num != OPCODE_DOT_PRODUCT_3 &&
          op->opcode->num != OPCODE_DOT_PRODUCT_4) || !Vector(op->dest)) break;
      const auto* store = op->next;
      if (!Clean(store, first) || store->opcode->num != OPCODE_STORE_CONTEXT ||
          !Slot(store) || store->src2.value != op->dest) break;
      // Frontends may evaluate either input first. Never exchange the
      // multiplication operands; NaN payload selection depends on the order.
      const bool forward = op->src1.value == a->dest;
      const Instr* l = forward ? a : b;
      const Instr* r = forward ? b : a;
      if (!word_access::OnlyUse(l, op, op->src1.value) ||
          !word_access::OnlyUse(r, op, op->src2.value)) break;
      Product p{marker, op->dest, uint32_t(l->src1.offset),
                uint32_t(r->src1.offset), uint32_t(store->src1.offset),
                op->opcode->num == OPCODE_DOT_PRODUCT_3};
      if (count) {
        const auto& prior = items[count - 1];
        if (p.xyz != prior.xyz) break;
        if (p.Uses(prior.target) ||
            (p.left != prior.target && prior.Uses(p.left)) ||
            (p.right != prior.target && prior.Uses(p.right))) reusable = true;
      }
      reusable |= p.left == p.right;
      items[count++] = p;
      marker = after = store->next;
      if (!Clean(marker, first) || marker->opcode->num != OPCODE_SOURCE_OFFSET)
        break;
      a = marker->next;
    }
    return reusable;
  }
};

// Keep Xenia's double-precision products, association of additions,
// conversion, MXCSR mode and exceptional-result handling. No FMA or DPPS.
template <typename Emitter, typename Mask, typename Finish>
uint32_t Emit(Emitter& e, const Run& run, Mask mask, Finish finish) {
  static_assert(Emitter::XMM_COUNT == 12);
  const auto base = e.GetContextReg();
  uint32_t resident = UINT32_MAX;
  uint32_t avoided = 0;
  for (unsigned n = 0; n < run.count; ++n) {
    const Product& p = run.items[n];
    if (p.marker) e.MarkSourceOffset(p.marker);
    if (p.xyz) e.vmovaps(e.xmm2, mask(e));
    auto convert = [&](uint32_t slot, Xbyak::Ymm reg) {
      // The preceding result (including the exception path) is already
      // rounded and broadcast in its assigned XMM. The intervening store
      // and source marker do not clobber it. A prior result may alias this
      // operation's destination, but all input reads precede the finish.
      if (n && slot == run.items[n - 1].target) {
        Xbyak::Xmm prev;
        e.SetupReg(run.items[n - 1].result, prev);
        if (p.xyz) {
          e.vandps(e.xmm3, e.xmm2, prev);
          e.vcvtps2pd(reg, e.xmm3);
        } else {
          e.vcvtps2pd(reg, prev);
        }
        ++avoided;
        return;
      }
      if (p.xyz) {
        e.vandps(e.xmm3, e.xmm2, e.ptr[base + slot]);
        e.vcvtps2pd(reg, e.xmm3);
      } else {
        e.vcvtps2pd(reg, e.ptr[base + slot]);
      }
    };
    if (!p.Uses(resident)) {
      const bool prefer_right = n + 1 < run.count && p.right != p.target &&
                                run.items[n + 1].Uses(p.right);
      resident = prefer_right ? p.right : p.left;
      convert(resident, e.ymm0);
    } else {
      ++avoided;
    }
    if (p.left == p.right) {
      e.vmulpd(e.ymm3, e.ymm0, e.ymm0);
      ++avoided;
    } else if (p.left == resident) {
      convert(p.right, e.ymm1);
      e.vmulpd(e.ymm3, e.ymm0, e.ymm1);
    } else {
      convert(p.left, e.ymm1);
      e.vmulpd(e.ymm3, e.ymm1, e.ymm0);
    }
    e.vextractf128(e.xmm2, e.ymm3, 1);
    if (p.xyz) {
      e.vunpckhpd(e.xmm1, e.xmm3, e.xmm3);
      e.vaddsd(e.xmm3, e.xmm3, e.xmm2);
    } else {
      e.vaddpd(e.xmm3, e.xmm3, e.xmm2);
      e.vunpckhpd(e.xmm1, e.xmm3, e.xmm3);
    }
    e.vaddsd(e.xmm2, e.xmm3, e.xmm1);
    e.vcvtsd2ss(e.xmm1, e.xmm2);
    Xbyak::Xmm dest;
    e.SetupReg(p.result, dest);
    finish(e, dest);
    e.vmovaps(e.ptr[base + p.target], dest);
    if (p.target == resident) resident = UINT32_MAX;
  }
  return avoided;
}

}  // namespace xe::cpu::backend::x64::dot_stream
#endif  // XENIA_CPU_BACKEND_X64_X64_DOT_STREAM_H_
