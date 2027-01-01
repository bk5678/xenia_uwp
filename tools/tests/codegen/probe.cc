// Released under the BSD license in LICENSE.
// This host-side test enters Xenia at the decoded instruction or
// HIR stage. It does not read a game, run a console or measure frame time.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "xenia/cpu/backend/machine_info.h"
#include "xenia/cpu/backend/x64/x64_dot_stream.h"
#include "xenia/cpu/backend/x64/x64_guest_links.h"
#include "xenia/cpu/backend/x64/x64_numeric_stream.h"
#include "xenia/cpu/backend/x64/x64_mode_path.h"
#include "xenia/cpu/compiler/compiler.h"
#include "xenia/cpu/compiler/passes/conditional_group_pass.h"
#include "xenia/cpu/compiler/passes/constant_propagation_pass.h"
#include "xenia/cpu/compiler/passes/context_promotion_pass.h"
#include "xenia/cpu/compiler/passes/control_flow_analysis_pass.h"
#include "xenia/cpu/compiler/passes/control_flow_simplification_pass.h"
#include "xenia/cpu/compiler/passes/dead_code_elimination_pass.h"
#include "xenia/cpu/compiler/passes/finalization_pass.h"
#include "xenia/cpu/compiler/passes/memory_sequence_combination_pass.h"
#include "xenia/cpu/compiler/passes/register_allocation_pass.h"
#include "xenia/cpu/compiler/passes/simplification_pass.h"
#include "xenia/cpu/ppc/ppc_hir_builder.h"
#include "xenia/cpu/ppc/ppc_instr.h"

namespace cvars { bool debug = false; }
namespace xe::cpu::ppc {
int InstrEmit_lfs(PPCHIRBuilder&, const InstrData&);
int InstrEmit_lfd(PPCHIRBuilder&, const InstrData&);
int InstrEmit_stfs(PPCHIRBuilder&, const InstrData&);
int InstrEmit_stfd(PPCHIRBuilder&, const InstrData&);
int InstrEmit_vmsum3fp128(PPCHIRBuilder&, const InstrData&);
int InstrEmit_vmsum4fp128(PPCHIRBuilder&, const InstrData&);
}  // namespace xe::cpu::ppc

using namespace xe::cpu;
using namespace xe::cpu::hir;
using namespace xe::cpu::compiler;
namespace host = xe::cpu::backend::x64;

static void Compile(HIRBuilder& b, bool movbe) {
  using Set = backend::MachineInfo::RegisterSet;
  backend::MachineInfo machine{};
  machine.supports_extended_load_store = movbe;
  auto& gpr = machine.register_sets[0];
  gpr.types = Set::INT_TYPES;
  gpr.id = 0;
  gpr.count = 7;
  auto& vector = machine.register_sets[1];
  vector.types = Set::FLOAT_TYPES | Set::VEC_TYPES;
  vector.id = 1;
  vector.count = 12;
  b.Return();
  if (!b.Finalize()) std::abort();
  Compiler compiler(nullptr);
  compiler.AddPass(std::make_unique<passes::ControlFlowAnalysisPass>());
  compiler.AddPass(std::make_unique<passes::ControlFlowSimplificationPass>());
  compiler.AddPass(std::make_unique<passes::ContextPromotionPass>());
  auto group = std::make_unique<passes::ConditionalGroupPass>();
  group->AddPass(std::make_unique<passes::SimplificationPass>());
  group->AddPass(std::make_unique<passes::ConstantPropagationPass>());
  compiler.AddPass(std::move(group));
  if (movbe)
    compiler.AddPass(std::make_unique<passes::MemorySequenceCombinationPass>());
  compiler.AddPass(std::make_unique<passes::SimplificationPass>());
  compiler.AddPass(std::make_unique<passes::DeadCodeEliminationPass>());
  compiler.AddPass(std::make_unique<passes::RegisterAllocationPass>(&machine));
  compiler.AddPass(std::make_unique<passes::FinalizationPass>());
  if (!compiler.Compile(&b)) std::abort();
}

#ifndef XENIA_CODEGEN_LIBRARY
struct Stats {
  unsigned inputs = 0, reached = 0, sites = 0, expected = 0;
  void Add(unsigned hits, unsigned length) {
    ++inputs;
    reached += hits == length;
    sites += hits;
    expected += length;
  }
  bool Report(const char* test) const {
    std::printf("%s combinations %u/%u, sites %u/%u\n",
                test, reached, inputs, sites, expected);
    return inputs && reached == inputs && sites == expected;
  }
};

static unsigned Operands(bool movbe, bool write, bool single, bool dot,
                         unsigned length, int start, int stride) {
  ppc::PPCHIRBuilder b(nullptr);
  b.MakeCurrent();
  b.optimize_integer_branches_ = true;
  for (unsigned i = 0; i < length; ++i) {
    ppc::InstrData bits{};
    bits.address = 0x40000 + i * 4;
    b.SourceOffset(bits.address);
    // Same per-instruction cursor reset as PPCHIRBuilder::Emit.
    b.trace_info_.dest_count = 0;
    int error = 0;
    if (dot) {
      unsigned slot = (unsigned(start) + 29u) % 40u;
      unsigned other = 40 + (i * uint32_t(stride) + unsigned(start)) % 40;
      const unsigned out = 85 + i + (unsigned(start) + uint32_t(stride)) % 35;
      if (stride == 1) other = slot;
      if (write ^ (stride < 0 && (i & 1))) std::swap(slot, other);
      auto& vec = bits.VX128;
      vec.VA128l = slot & 31;
      vec.VA128h = (slot >> 5) & 1;
      vec.VA128H = slot >> 6;
      vec.VB128l = other & 31;
      vec.VB128h = other >> 5;
      vec.VD128l = out & 31;
      vec.VD128h = out >> 5;
      error = single ? ppc::InstrEmit_vmsum3fp128(b, bits)
                     : ppc::InstrEmit_vmsum4fp128(b, bits);
    } else {
      bits.D.RT = i + 1;
      bits.D.RA = 3;
      bits.D.DS = uint16_t(start + int(i) * stride);
      if (write)
        error = single ? ppc::InstrEmit_stfs(b, bits)
                       : ppc::InstrEmit_stfd(b, bits);
      else
        error = single ? ppc::InstrEmit_lfs(b, bits)
                       : ppc::InstrEmit_lfd(b, bits);
    }
    if (error) std::abort();
  }
  Compile(b, movbe);
  unsigned hits = 0;
  for (const auto* block = b.first_block(); block; block = block->next) {
    for (const Instr* i = block->instr_head; i;) {
      host::dot_stream::Run products{};
      host::numeric_stream::Run memory{};
      if (dot && i->opcode->num == OPCODE_LOAD_CONTEXT &&
          i->dest && i->dest->type == VEC128_TYPE && products.Plan(i)) {
        hits += products.count;
        i = products.after;
      } else if (!dot && i->prev &&
                 (i->prev->opcode->num == OPCODE_SOURCE_OFFSET ||
                  i->prev->opcode->num == OPCODE_LOAD_CONTEXT) &&
                 memory.Plan(i, 7, 12, [](const Instr*) { return false; })) {
        if (memory.lanes[0].single != single) std::abort();
        hits += memory.count;
        i = memory.after;
      } else {
        i = i->next;
      }
    }
  }
  b.RemoveCurrent();
  return hits;
}

// This path starts at HIR. A missing function or target must not be
// resolved while processing this synthetic input.
static unsigned Links(bool conditional, bool indirect, bool movbe,
                      unsigned length) {
  HIRBuilder b;
  b.MakeCurrent();
  for (unsigned i = 0; i < length; ++i) {
    uint32_t address = 0x82000000 + 4 * i;
    b.SourceOffset(address);
    auto* target = indirect
        ? b.LoadContext(offsetof(ppc::PPCContext, ctr), INT64_TYPE) : nullptr;
    auto* condition = conditional
        ? b.LoadContext(offsetof(ppc::PPCContext, cr0), INT8_TYPE) : nullptr;
    auto* ra = b.LoadConstantUint64(address + 4);
    b.SetReturnAddress(ra);
    b.StoreContext(offsetof(ppc::PPCContext, lr), ra);
    if (indirect) {
      if (conditional) b.CallIndirectTrue(condition, target);
      else b.CallIndirect(target);
    } else {
      if (conditional) b.CallTrue(condition, nullptr);
      else b.Call(nullptr);
    }
  }
  Compile(b, movbe);
  const auto sites = host::guest_links::Count(b.first_block());
  b.RemoveCurrent();
  return sites;
}

static unsigned Modes(bool jump_true, bool movbe, unsigned length) {
  HIRBuilder b;
  b.MakeCurrent();
  auto add = [&](unsigned i) {
    b.SourceOffset(0x40000 + 4 * i);
    constexpr size_t slot = offsetof(ppc::PPCContext, f);
    auto* a = b.LoadContext(slot + (i % 4) * 8, FLOAT64_TYPE);
    auto* c = b.LoadContext(slot + 48, FLOAT64_TYPE);
    b.StoreContext(slot + (i % 4) * 8, b.Add(a, c));
  };
  for (unsigned i = 0; i < length; ++i) {
    auto* skip = b.NewLabel();
    add(3*i);
    b.SourceOffset(0x40004 + 12 * i);
    auto* cond = b.LoadContext(offsetof(ppc::PPCContext, cr0), INT8_TYPE);
    if (jump_true) b.BranchTrue(cond, skip);
    else b.BranchFalse(cond, skip);
    add(3*i+2);
    b.MarkLabel(skip);
  }
  add(3*length);
  Compile(b, movbe);
  bool leaf = false;
  if (host::guest_links::Count(b.first_block(), &leaf) || !leaf) std::abort();
  host::mode_path::Targets targets;
  targets.Analyze(b.first_block());
  unsigned hits = 0;
  unsigned mode = 0;
  for (auto* block = b.first_block(); block; block = block->next) {
    bool inherited = targets.Agrees(block, mode);
    if (!inherited) mode = 0;
    for (auto* i = block->instr_head; i; i = i->next) {
      if (i->opcode->num == OPCODE_ADD && i->dest->type == FLOAT64_TYPE) {
        if (inherited) ++hits;
        inherited = false;
        mode = 1;
      }
      targets.Branch(i, mode);
    }
    if (inherited) std::abort();
  }
  b.RemoveCurrent();
  return hits;
}

int main() {
  Stats mem[2], dots, calls, mode_paths;
  for (bool m : {false, true}) {
    for (bool w : {false, true}) {
      for (unsigned n = 1; n <= 128; ++n) mode_paths.Add(Modes(w, m, n), n);
      for (bool f : {false, true}) {
        for (unsigned n = 3; n <= 8; ++n) {
          for (int start : {-16383, -129, -8, -4, 0, 21, 128, 8192}) {
            for (int delta : {-64, -8, -4, 1, 4, 8, 16, 49}) {
              mem[f].Add(Operands(m, w, f, false, n, start, delta), n);
              dots.Add(Operands(m, w, f, true, n, start, delta), n);
            }
          }
        }
        for (unsigned n = 1; n <= 128; ++n) {
          calls.Add(Links(w, f, m, n), n);
        }
      }
    }
  }
  return mem[0].Report("64-bit FPR") &&
         mem[1].Report("32-bit FPR candidate") &&
         dots.Report("VMX dot") && calls.Report("HIR guest link") &&
         mode_paths.Report("HIR FP join") ? 0 : 1;
}
#endif
