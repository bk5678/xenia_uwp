/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_CPU_BACKEND_X64_X64_NUMERIC_STREAM_H_
#define XENIA_CPU_BACKEND_X64_X64_NUMERIC_STREAM_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "xenia/cpu/backend/x64/x64_word_access.h"

namespace xe::cpu::backend::x64::numeric_stream {
using namespace xe::cpu::hir;
using word_access::OnlyUse;

// Post-allocation recognizer for ordinary D-form lfs, lfd, stfs and stfd.
// An update-form instruction has another consumer of the address and must
// keep the original sequence. Do not extend a value's lifetime in a GPR.
struct Lane {
  const Instr* marker;
  const Instr* memory;
  const Instr* context;
  const Value* fp;
  int32_t displacement;
  bool write;
  bool single;
  bool direct;
};

inline bool Register(const Value* value, TypeName type, unsigned limit) {
  return value && !value->IsConstant() && value->type == type &&
         uint32_t(value->reg.index) < limit;
}
inline bool Fpr(const Instr* op) {
  const size_t offset = op->src1.offset - offsetof(ppc::PPCContext, f);
  return !(offset & 7) && offset < sizeof(ppc::PPCContext::f);
}
inline bool Clean(const Instr* op, const Instr* marker, Opcode code) {
  return op && op->block == marker->block && op->opcode->num == code &&
         !op->flags && !op->backend_flags;
}
inline bool Conversion(const Instr* op, const Instr* marker) {
  return op && op->block == marker->block && op->opcode->num == OPCODE_CONVERT &&
         (op->flags == 0 || op->flags == ROUND_DYNAMIC) && !op->backend_flags;
}

inline bool Decode(const Instr* marker, const Instr* start, unsigned gprs,
                   unsigned xmms, Lane& lane, const Instr*& next,
                   const Value*& base) {
  if (!marker || !start || start->block != marker->block ||
      !Clean(marker, marker, OPCODE_SOURCE_OFFSET)) return false;
  const Instr* op = start;
  const Instr* add = nullptr;
  const Value* input = nullptr;
  int32_t displacement = 0;
  if (op->opcode->num == OPCODE_ADD || op->opcode->num == OPCODE_SUB) {
    if (op->flags || op->backend_flags ||
        !Register(op->dest, INT64_TYPE, gprs) || !op->src2.value ||
        op->src2.value->type != INT64_TYPE ||
        !op->src2.value->IsConstant()) return false;
    add = op;
    input = op->src1.value;
    uint32_t d = uint32_t(op->src2.value->constant.i64);
    if (op->opcode->num == OPCODE_SUB) d = 0u - d;
    displacement = int32_t(d);
    if (displacement < -32768 || displacement > 32767) return false;
    op = op->next;
  }
  if (!op || op->block != marker->block || op->backend_flags) return false;
  const bool write = op->opcode->num != OPCODE_LOAD;
  const Instr* mem = nullptr;
  const Instr* context = nullptr;
  const Value* fp = nullptr;
  bool direct = false;
  bool separate = false;
  bool single;
  if (!write) {
    mem = op;
    if (!mem->dest) return false;
    const Instr* raw = mem;
    if (Clean(mem->next, marker, OPCODE_BYTE_SWAP)) {
      raw = mem->next;
      if (!Register(raw->dest, mem->dest->type, gprs) ||
          !OnlyUse(mem, raw, raw->src1.value)) return false;
      separate = true;
    }
    const Instr* cast = raw->next;
    if (!Clean(cast, marker, OPCODE_CAST) ||
        !OnlyUse(raw, cast, cast->src1.value)) return false;
    single = mem->dest->type == INT32_TYPE;
    if (!Register(mem->dest, single ? INT32_TYPE : INT64_TYPE, gprs) ||
        !Register(cast->dest, single ? FLOAT32_TYPE : FLOAT64_TYPE, xmms))
      return false;
    const Instr* result = cast;
    if (single) {
      result = cast->next;
      if (!Conversion(result, marker) ||
          !Register(result->dest, FLOAT64_TYPE, xmms) ||
          !OnlyUse(cast, result, result->src1.value)) return false;
    }
    fp = result->dest;
    next = result->next;
    if (Clean(next, marker, OPCODE_STORE_CONTEXT) && Fpr(next) &&
        next->src2.value == fp) {
      context = next;
      direct = !single && OnlyUse(result, context, fp);
      next = next->next;
    }
  } else {
    if (Clean(op, marker, OPCODE_LOAD_CONTEXT)) {
      if (!Fpr(op) || !Register(op->dest, FLOAT64_TYPE, xmms)) return false;
      context = op;
      op = op->next;
    }
    const Instr* source = op;
    single = Conversion(op, marker);
    if (single) {
      if (!Register(op->dest, FLOAT32_TYPE, xmms)) return false;
      op = op->next;
    }
    if (!Clean(op, marker, OPCODE_CAST) ||
        !Register(op->dest, single ? INT32_TYPE : INT64_TYPE, gprs) ||
        (single && !OnlyUse(source, op, op->src1.value))) return false;
    fp = source->src1.value;
    if (!Register(fp, FLOAT64_TYPE, xmms)) return false;
    if (context) {
      if (context->dest != fp) return false;
      direct = !single && OnlyUse(context, source, fp);
    }
    if (Clean(op->next, marker, OPCODE_BYTE_SWAP)) {
      const auto* swap = op->next;
      if (!Register(swap->dest, op->dest->type, gprs) ||
          !OnlyUse(op, swap, swap->src1.value)) return false;
      separate = true;
      op = swap;
    }
    mem = op->next;
    if (!mem || mem->opcode->num != OPCODE_STORE ||
        !OnlyUse(op, mem, mem->src2.value)) return false;
    next = mem->next;
  }
  if (mem->block != marker->block || mem->backend_flags ||
      mem->flags != (separate ? 0u : uint32_t(LOAD_STORE_BYTE_SWAP))) {
    return false;
  }
  if (add) {
    if (!OnlyUse(add, mem, mem->src1.value)) return false;
  } else {
    input = mem->src1.value;
  }
  if (!Register(input, INT64_TYPE, gprs) || (base && base != input))
    return false;
  base = input;
  lane = {marker, mem, context, fp, displacement, write, single, direct};
  return true;
}

struct Run {
  static constexpr unsigned kMax = 8;
  Lane lanes[kMax]{};
  unsigned count = 0;
  const Value* base = nullptr;
  const Instr* after = nullptr;
  int32_t lo = 0, hi = 0;

  template <typename IsDevice>
  bool Plan(const Instr* first, unsigned gprs, unsigned xmms,
            IsDevice is_device) {
    count = 0;
    base = nullptr;
    after = nullptr;
    const Instr* marker = first->prev;
    // The first base register may just have been loaded normally.
    if (marker && Clean(marker, first, OPCODE_LOAD_CONTEXT) &&
        Register(marker->dest, INT64_TYPE, gprs)) marker = marker->prev;
    while (marker && count < kMax && marker->block == first->block) {
      Lane& lane = lanes[count];
      const Instr* next;
      if (!Decode(marker, count ? marker->next : first, gprs, xmms, lane, next,
                  base) || (count && (lane.write != lanes[0].write ||
                                     lane.single != lanes[0].single)) ||
          is_device(lane.memory)) break;
      lo = count ? std::min(lo, lane.displacement) : lane.displacement;
      hi = count ? std::max(hi, lane.displacement) : lane.displacement;
      ++count;
      after = marker = next;
    }
    // The out-of-line boundary case is substantial. Keep short sequences
    // on the original path, except for direct double saves and restores.
    return count >= 3 || (count == 2 && lanes[0].direct && lanes[1].direct);
  }
};

// CvtSS2SD and CvtSD2SS quiet signalling NaNs. Restore the input quiet
// bit on the unordered path, just like scalar_folds::TryFloat. Use XMM0
// for the private single-precision value so the source survives conversion.
// The memory address in RDX and the allocator's GPRs are never clobbered.
template <typename Emitter>
void RepairNaN(Emitter& e, Xbyak::Xmm fp, bool writing) {
  // CVT always produces a quiet NaN for unordered input. Leave it alone
  // for qNaN. Only a signalling input needs one bit cleared.
  Xbyak::Label done;
  if (writing) {
    e.vmovq(e.rcx, fp);
    e.bt(e.rcx, 51);
    e.jc(done, e.T_SHORT);
    e.and_(e.eax, ~(1u << 22));
  } else {
    e.bt(e.eax, 22);
    e.jc(done, e.T_SHORT);
    e.vmovq(e.rcx, fp);
    e.btr(e.rcx, 51);
    e.vmovq(fp, e.rcx);
  }
  e.L(done);
}

template <bool Mixed, typename Emitter>
void Convert(Emitter& e, Xbyak::Xmm fp, bool writing) {
  if (writing) {
    e.vucomisd(fp, fp);
    // The omitted AVX merge input would depend on the last use of XMM0.
    // The private result only needs its low dword. Merge from the source.
    e.vcvtsd2ss(e.xmm0, fp, fp);
    e.vmovd(e.eax, e.xmm0);
  } else {
    e.vmovd(e.xmm0, e.eax);
    // Drop the sign without another FP comparison. Shifting a float's
    // raw bits left once puts both infinities at 0xFF000000. Only NaNs
    // are above it (unsigned). Keep EAX intact for the signaling bit.
    e.lea(e.ecx, e.ptr[e.rax + e.rax]);
    e.vcvtss2sd(fp, e.xmm0, e.xmm0);
    e.cmp(e.ecx, 0xFF000000u);
  }
  // CVT and MOV preserve flags after the store test. The mixed path is
  // itself emitted in the tail, so never enqueue more work from there.
  if constexpr (Mixed) {
    Xbyak::Label done;
    if (writing) e.jnp(done, e.T_SHORT);
    else e.jbe(done, e.T_SHORT);
    RepairNaN(e, fp, writing);
    e.L(done);
  } else {
    auto& resume = e.NewCachedLabel();
    auto& cold = e.AddToTail(
        [fp, writing, &resume](Emitter& host, Xbyak::Label& label) {
          host.L(label);
          RepairNaN(host, fp, writing);
          host.jmp(resume, host.T_NEAR);
        });
    if (writing) e.jp(cold, e.T_NEAR);
    else e.ja(cold, e.T_NEAR);
    e.L(resume);
  }
}

template <bool Mixed, typename Emitter>
void Access(Emitter& e, const Lane& lane, int32_t displacement, bool movbe) {
  Xbyak::Xmm fp;
  if (!lane.direct) e.SetupReg(lane.fp, fp);
  const auto address = e.GetMembaseReg() + e.rdx + displacement;
  const auto offset = lane.context ? uint32_t(lane.context->src1.offset) : 0;
  const auto slot = e.qword[e.GetContextReg() + offset];
  if (lane.write) {
    if (lane.direct) {
      e.mov(e.rax, slot);
    } else {
      if (lane.context) e.vmovsd(fp, slot);
      if (lane.single) {
        Convert<Mixed>(e, fp, true);
      } else {
        e.vmovq(e.rax, fp);
      }
    }
    if (lane.single) {
      if (movbe) {
        e.movbe(e.dword[address], e.eax);
      } else {
        e.bswap(e.eax);
        e.mov(e.dword[address], e.eax);
      }
    } else if (movbe) {
      e.movbe(e.qword[address], e.rax);
    } else {
      e.bswap(e.rax);
      e.mov(e.qword[address], e.rax);
    }
  } else {
    if (lane.single) {
      if (movbe) {
        e.movbe(e.eax, e.dword[address]);
      } else {
        e.mov(e.eax, e.dword[address]);
        e.bswap(e.eax);
      }
      Convert<Mixed>(e, fp, false);
    } else {
      if (movbe) {
        e.movbe(e.rax, e.qword[address]);
      } else {
        e.mov(e.rax, e.qword[address]);
        e.bswap(e.rax);
      }
      if (lane.direct) {
        e.mov(slot, e.rax);
        return;
      }
      e.vmovq(fp, e.rax);
    }
    if (lane.context) e.vmovsd(slot, fp);
  }
}

// Use the lowest guest effective address as the window base. The low
// path needs just one comparison against (E0 - span). Addition is 32-bit:
// crossing zero, a mapping boundary, or the correction's own wrap takes
// the exact per-access fallback. Never combine or widen guest memory ops.
template <typename Emitter, typename Adjust>
void Emit(Emitter& e, const Run& run, bool movbe, Adjust adjust) {
  Xbyak::Reg64 base;
  e.SetupReg(run.base, base);
  const uint32_t span = uint32_t(run.hi - run.lo);
  auto& ready = e.NewCachedLabel();
  auto& resume = e.NewCachedLabel();
  auto& boundary = e.AddToTail(
      [run, movbe, adjust, base, span, &ready, &resume](
          Emitter& host, Xbyak::Label& label) {
        host.L(label);
        Xbyak::Label mixed;
        host.cmp(host.edx, host.GetContextReg().cvt32());
        host.jb(mixed, host.T_SHORT);
        host.cmp(host.edx, UINT32_MAX - 0x1000u - span);
        host.ja(mixed, host.T_SHORT);
        adjust(host);
        host.jmp(ready, host.T_NEAR);
        host.L(mixed);
        for (unsigned i = 0; i < run.count; ++i) {
          const auto& lane = run.lanes[i];
          host.MarkSourceOffset(lane.marker);
          host.lea(host.edx, host.ptr[base + lane.displacement]);
          host.cmp(host.edx, host.GetContextReg().cvt32());
          Xbyak::Label low;
          host.jb(low, host.T_SHORT);
          adjust(host);
          host.L(low);
          Access<true>(host, lane, 0, movbe);
        }
        host.jmp(resume, host.T_NEAR);
      });
  e.lea(e.edx, e.ptr[base + run.lo]);
  if (span) {
    e.lea(e.eax, e.ptr[e.GetContextReg() - int32_t(span)]);
    e.cmp(e.edx, e.eax);
  } else {
    e.cmp(e.edx, e.GetContextReg().cvt32());
  }
  e.jae(boundary, e.T_NEAR);
  e.L(ready);
  for (unsigned i = 0; i < run.count; ++i) {
    const auto& lane = run.lanes[i];
    if (i) e.MarkSourceOffset(lane.marker);
    Access<false>(e, lane, lane.displacement - run.lo, movbe);
  }
  e.L(resume);
}
}  // namespace xe::cpu::backend::x64::numeric_stream
#endif  // XENIA_CPU_BACKEND_X64_X64_NUMERIC_STREAM_H_
