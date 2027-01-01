// Released under the BSD license in LICENSE.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <random>

#include "xenia/cpu/backend/x64/x64_mode_path.h"

using namespace xe::cpu::hir;
namespace mode = xe::cpu::backend::x64::mode_path;

static constexpr unsigned kBlocks = 32;
static_assert(kBlocks == 32);

// An oracle for agreeing incoming modes based on concrete label identity,
// without relying on the analysis edges used before HIR finalization.
struct Graph {
  Block blocks[kBlocks]{};
  Instr ops[kBlocks]{};
  OpcodeInfo opcodes[kBlocks]{};
  Label labels[kBlocks][2]{};

  Graph() {
    for (unsigned b = 0; b < kBlocks; ++b) {
      auto& block = blocks[b];
      block.ordinal = uint16_t(b);
      if (b) block.prev = blocks + b - 1;
      if (b + 1 < kBlocks) block.next = blocks + b + 1;
      block.instr_head = block.instr_tail = ops + b;
      ops[b].block = &block;
      ops[b].opcode = opcodes + b;
      opcodes[b].num = b & 1 ? OPCODE_BRANCH_TRUE : OPCODE_BRANCH_FALSE;
      block.label_head = labels[b];
      block.label_tail = labels[b] + 1;
      for (unsigned l = 0; l < 2; ++l) {
        labels[b][l].block = &block;
        labels[b][l].id = 2 * b + l;
      }
      labels[b][0].next = labels[b] + 1;
      labels[b][1].prev = labels[b];
      ops[b].src2.label = &labels[0][b & 1];
    }
    opcodes[kBlocks - 1].num = OPCODE_RETURN;
  }

  uint32_t mask(unsigned query, const unsigned* modes = nullptr,
                unsigned omit = UINT32_MAX) {
    mode::Targets targets;
    targets.Analyze(blocks);
    uint32_t result = 0;
    for (unsigned b = 0; b < kBlocks; ++b) {
      if (targets.Agrees(blocks + b, query)) result |= 1u << b;
      if (b != omit) targets.Branch(ops + b, modes ? modes[b] : 1);
    }
    return result;
  }
};

void MixedFilter() {
  Graph graph;
  mode::Targets targets;
  Value fp{}, vec{};
  fp.type = FLOAT64_TYPE;
  vec.type = VEC128_TYPE;
  graph.ops[0].dest = &fp;
  targets.Analyze(graph.blocks);
  assert(targets.allowed());
  for (unsigned s = 0; s < 3; ++s) {
    auto& op = graph.ops[10];
    auto& opcode = graph.opcodes[10];
    opcode.num = OPCODE_ADD;
    opcode.signature = OPCODE_SIG_TYPE_V << (3 * (1 + s));
    op.srcs[s].value = &vec;
    targets.Analyze(graph.blocks);
    assert(!targets.allowed());
    op.srcs[s].value = &fp;
    targets.Analyze(graph.blocks);
    assert(targets.allowed());
  }
  graph.ops[8].dest = &vec;
  fp.type = FLOAT32_TYPE;
  targets.Analyze(graph.blocks);
  assert(!targets.allowed());
  fp.type = INT64_TYPE;
  targets.Analyze(graph.blocks);
  assert(targets.allowed());
}

void ControlFlow() {
  std::mt19937 random(98741);
  Graph g;
  unsigned modes[kBlocks];
  std::fill(modes, modes + kBlocks, 1);
  for (unsigned i = 0; i + 1 < kBlocks; ++i) {
    g.ops[i].src2.label = &g.labels[i + 1][i & 1];
  }
  assert(g.mask(1) == 0xFFFFFFFEu);
  assert(!g.mask(0) && !g.mask(2));
  assert(g.mask(1, modes, 2) == 0xFFFFFFF6u);
  modes[0] = 0;
  assert(g.mask(1, modes) == 0xFFFFFFFCu);
  modes[0] = 2;
  g.ops[0].src2.label = &g.labels[2][0];
  assert(g.mask(1, modes) == 0xFFFFFFF8u);
  assert(!g.mask(2, modes));
  g.ops[2].src2.label = &g.labels[1][1];
  assert(g.mask(1) == 0xFFFFFFF4u);
  g.ops[0].src2.label = nullptr;
  assert(!g.mask(1));
  for (auto op : {OPCODE_SET_ROUNDING_MODE, OPCODE_SET_NJM}) {
    g.opcodes[0].num = op;
    assert(!g.mask(1));
  }
  unsigned accepted = 0;
  for (int test = 0; test < 4096; ++test) {
    unsigned query = 1 + (random() & 1);
    uint32_t matching = 0, blocked = 0;
    unsigned omit = random() % kBlocks;
    for (unsigned b = 0; b < kBlocks - 1; ++b) {
      unsigned target = random() % kBlocks;
      auto* label = &g.labels[target][random() & 1];
      modes[b] = random() % 3;
      switch (random() % 5) {
        case 0:
          g.opcodes[b].num = OPCODE_BRANCH;
          g.ops[b].src1.label = label;
          blocked |= 1u << target;
          break;
        case 1:
          g.opcodes[b].num = OPCODE_CALL;
          continue;
        default:
          g.opcodes[b].num = random() & 1 ? OPCODE_BRANCH_TRUE : OPCODE_BRANCH_FALSE;
          g.ops[b].src2.label = label;
          if (b < target && modes[b] == query && b != omit) matching |= 1u << target;
          else blocked |= 1u << target;
          break;
      }
    }
    assert(g.mask(query, modes, omit) == (matching & ~blocked));
    if (matching & ~blocked) ++accepted;
  }
  assert(accepted > 1000);
}

struct alignas(16) State {
  uint32_t flags, fpu, vmx, after;
  uint32_t lhs[4], rhs[4];
  uint32_t output[kBlocks][4];
};
enum class Style { Baseline, Byte, Carry, Inline };
struct Code : Xbyak::CodeGenerator {
  using Fn = void (*)(State*, uint32_t);
  unsigned bytes = 0;
  explicit Code() : Xbyak::CodeGenerator(16384) {}
  Fn Build(uint32_t pattern, uint32_t edges, Style style, bool measure = false) {
    // Clang's function sanitizer reads eight bytes before indirect call
    // targets. Keep that probe in the mapping without shifting alignment.
    nop(64);
    const auto entry_point = getCurr<Fn>();
    Xbyak::Label again;
    Xbyak::Label slow[kBlocks], resume[kBlocks];
#ifdef _WIN32
    mov(r10, rcx);
    mov(r11d, edx);
#else
    mov(r10, rdi);
    mov(r11d, esi);
#endif
    vmovaps(xmm0, ptr[r10 + offsetof(State, lhs)]);
    vmovaps(xmm1, ptr[r10 + offsetof(State, rhs)]);
    const auto flags = dword[r10 + offsetof(State, flags)];
    L(again);
    auto vmx = [&](unsigned i) { return (pattern >> i) & 1; };
    auto known = [&](unsigned i) {
      return i && ((edges >> i) & 1) && style >= Style::Carry;
    };
    auto inlined = [&](unsigned i) {
      return style == Style::Inline && !known(i) && i && vmx(i) != vmx(i - 1);
    };
    auto load = [&](unsigned i) {
      vldmxcsr(dword[r10 + (vmx(i) ? offsetof(State, vmx) : offsetof(State, fpu))]);
    };
    auto update = [&](unsigned i) {
      if (style == Style::Inline) {
        if (vmx(i)) mode::Set<false>(*this, flags);
        else mode::Set<true>(*this, flags);
      } else if (vmx(i)) bts(flags, 0);
      else btr(flags, 0);
    };
    for (unsigned i = 0; i < kBlocks; ++i) {
      if (known(i)) {
        if (vmx(i) != vmx(i - 1)) {
          load(i);
          update(i);
        }
      } else if (inlined(i)) {
        if (vmx(i)) mode::LikelyChange<false>(*this, flags, [&] {load(i);});
        else mode::LikelyChange<true>(*this, flags, [&] {load(i);});
      } else {
        if (style == Style::Baseline) {
          bt(flags, 0);
          if (vmx(i)) jnc(slow[i], T_NEAR);
          else jc(slow[i], T_NEAR);
        } else if (vmx(i)) {
          mode::BranchIfDifferent<false>(*this, flags, slow[i]);
        } else {
          mode::BranchIfDifferent<true>(*this, flags, slow[i]);
        }
        L(resume[i]);
      }
      vaddps(xmm2, xmm0, xmm1);
      if (!measure || i == kBlocks - 1) {
        vmovaps(ptr[r10 + offsetof(State, output) + i * 16], xmm2);
      }
    }
    dec(r11d);
    jnz(again, T_NEAR);
    vstmxcsr(dword[r10 + offsetof(State, after)]);
    ret();
    bytes = unsigned(getSize() - 64);
    for (unsigned i = 0; i < kBlocks; ++i) {
      if (known(i) || inlined(i)) continue;
      L(slow[i]);
      update(i);
      load(i);
      jmp(resume[i], T_NEAR);
    }
    ready();
    return entry_point;
  }
};

State Make(uint32_t flags, unsigned rounding) {
  State s{};
  s.flags = flags;
  s.fpu = 0x1F80 | ((rounding & 3) << 13);
  s.vmx = 0x9FC0 | (((rounding >> 2) & 3) << 13);
  s.lhs[0] = 0x3F800000;
  s.lhs[1] = 0xBF800000;
  s.lhs[2] = 0x00800000;
  s.lhs[3] = 0x7FC12980;
  s.rhs[0] = 0x33800000;
  s.rhs[1] = 0xB3800000;
  s.rhs[2] = 0x807FFFFF;
  s.rhs[3] = 0x7F804201;
  return s;
}


// Actually take both sides of conditional branches. Each forward join
// has a chance to change mode, or to skip all changes from earlier blocks.
struct BranchCode : Xbyak::CodeGenerator {
  explicit BranchCode() : Xbyak::CodeGenerator(16384) {}
  unsigned kept = 0;
  Code::Fn Build(const Graph& graph, uint32_t pattern, bool optimize) {
    // Clang's function sanitizer reads eight bytes before indirect call
    // targets. Keep that probe in the mapping without shifting alignment.
    nop(64);
    const auto entry_point = getCurr<Code::Fn>();
    Xbyak::Label labels[kBlocks];
    mode::Targets targets;
    targets.Analyze(graph.blocks);
#ifdef _WIN32
    mov(r10, rcx);
    mov(r11d, edx);
#else
    mov(r10, rdi);
    mov(r11d, esi);
#endif
    vmovaps(xmm0, ptr[r10 + offsetof(State, lhs)]);
    vmovaps(xmm1, ptr[r10 + offsetof(State, rhs)]);
    const auto flags = dword[r10 + offsetof(State, flags)];
    unsigned known = 0;
    for (unsigned i = 0; i < kBlocks; ++i) {
      L(labels[i]);
      bool vmx = ((pattern >> i) & 1) != 0;
      const unsigned previous = known;
      if (optimize && targets.Agrees(graph.blocks + i, known)) ++kept;
      else known = 0;
      if (optimize && !known && previous && previous != 1u + vmx) {
        auto load = [&] {
          vldmxcsr(dword[r10 + (vmx ? offsetof(State, vmx) : offsetof(State, fpu))]);
        };
        if (vmx) mode::LikelyChange<false>(*this, flags, load);
        else mode::LikelyChange<true>(*this, flags, load);
      } else if (known != 1u + vmx) {
        Xbyak::Label reload, done;
        if (!known) {
          if (optimize) {
            if (vmx) mode::BranchIfDifferent<false>(*this, flags, reload);
            else mode::BranchIfDifferent<true>(*this, flags, reload);
          } else {
            bt(flags, 0);
            if (vmx) jnc(reload);
            else jc(reload);
          }
          jmp(done);
          L(reload);
        }
        if (optimize) {
          if (vmx) mode::Set<false>(*this, flags);
          else mode::Set<true>(*this, flags);
        } else if (vmx) bts(flags, 0);
        else btr(flags, 0);
        vldmxcsr(dword[r10 + (vmx ? offsetof(State, vmx) : offsetof(State, fpu))]);
        L(done);
      }
      known = 1u + vmx;
      vaddps(xmm2, xmm0, xmm1);
      vmovaps(ptr[r10 + offsetof(State, output) + i * 16], xmm2);
      if (i + 1 < kBlocks) {
        const auto* op = &graph.ops[i];
        const auto destination = op->src2.label->block->ordinal;
        assert(destination > i);
        bt(r11d, uint8_t(i));
        if (op->opcode->num == OPCODE_BRANCH_TRUE) jc(labels[destination], T_NEAR);
        else jnc(labels[destination], T_NEAR);
        targets.Branch(op, known);
      }
    }
    vstmxcsr(dword[r10 + offsetof(State, after)]);
    ret();
    ready();
    return entry_point;
  }
};

void TakenBranches() {
  unsigned original = _mm_getcsr();
  std::mt19937 random(5739);
  unsigned kept = 0;
  Graph graph;
  for (unsigned map = 0; map < 256; ++map) {
    for (unsigned i = 0; i + 1 < kBlocks; ++i) {
      const unsigned distance = std::min(1u + (map % 9), kBlocks - i - 1);
      const auto dest = i + 1 + random() % distance;
      graph.ops[i].src2.label = &graph.labels[dest][random() & 1];
    }
    uint32_t pattern = map == 0 ? 0u : uint32_t(random());
    BranchCode ref, candidate;
    auto run = ref.Build(graph, pattern, false);
    auto compare = candidate.Build(graph, pattern, true);
    kept += candidate.kept;
    for (unsigned test = 0; test < 256; ++test) {
      uint32_t inputs = test == 0 ? 0xAAAAAAAAu : test == 1 ? 0x55555555u : random();
      State a = Make(random(), test & 15);
      State b = a;
      unsigned before = a.flags & 1 ? a.vmx : a.fpu;
      _mm_setcsr(before);
      run(&a, inputs);
      _mm_setcsr(before);
      compare(&b, inputs);
      _mm_setcsr(original);
      assert(!std::memcmp(&a, &b, sizeof(State)));
    }
  }
  assert(kept > 1000);
  std::printf("PASS FP branch executions 65536, joins %u\n", kept);
}

void Correctness() {
  unsigned original = _mm_getcsr();
  std::mt19937 random(98770);
  Graph graph;
  for (unsigned p = 0; p < 128; ++p) {
    uint32_t pattern = p == 0 ? 0u : p == 1 ? ~0u :
                       p == 2 ? 0xAAAAAAAAu : uint32_t(random());
    for (unsigned i = 0; i < kBlocks - 1; ++i) {
      unsigned target = p % 4 ? random() % kBlocks : (i + 1);
      graph.ops[i].src2.label = &graph.labels[target][i & 1];
    }
    // Only inherit through matching joins. Include mode changes before
    // the first operation of the new block.
    uint32_t mask = graph.mask(1);
    Code baseline, bytes, carry, inlined;
    auto a = baseline.Build(pattern, mask, Style::Baseline);
    auto b = bytes.Build(pattern, mask, Style::Byte);
    auto c = carry.Build(pattern, mask, Style::Carry);
    auto d = inlined.Build(pattern, mask, Style::Inline);
    for (unsigned j = 0; j < 128; ++j) {
      State one = Make((random() & ~1u) | (j & 1), j >> 1);
      State two = one, three = one, four = one;
      unsigned before = (j & 1) ? one.vmx : one.fpu;
      before |= (j >> 5) & 3;
      uint32_t count = 1 + random() % 3;
      _mm_setcsr(before);
      a(&one, count);
      _mm_setcsr(before);
      b(&two, count);
      _mm_setcsr(before);
      c(&three, count);
      _mm_setcsr(before);
      d(&four, count);
      _mm_setcsr(original);
      assert((one.flags & 1) == (pattern >> 31));
      assert(!std::memcmp(&one, &two, sizeof(State)));
      assert(!std::memcmp(&one, &three, sizeof(State)));
      assert(!std::memcmp(&one, &four, sizeof(State)));
    }
  }
}

void Measure(uint32_t pattern, uint32_t edges, const char* label) {
  constexpr unsigned loops = 16384;
  constexpr int rounds = 11;
  unsigned original = _mm_getcsr();
  Code code[4];
  Code::Fn fn[4];
  double samples[4][rounds];
  for (int i = 0; i < 4; ++i) {
    fn[i] = code[i].Build(pattern, edges, Style(i), true);
  }
  State s = Make(0x7F02, 3);
  for (int n = -1; n < rounds; ++n) {
    for (int k = 0; k < 4; ++k) {
      unsigned i = (n + 1 + k) % 4;
      s.flags = 0x7F02;
      _mm_setcsr(s.fpu);
      auto start = std::chrono::steady_clock::now();
      fn[i](&s, loops);
      auto elapsed = std::chrono::steady_clock::now() - start;
      _mm_setcsr(original);
      if (n >= 0) samples[i][n] =
          std::chrono::duration<double, std::nano>(elapsed).count() /
          (loops * kBlocks);
    }
  }
  for (auto& sample : samples) std::sort(sample, sample + rounds);
  std::printf("FP modes %s body %u/%u/%u/%u ns %.3f/%.3f/%.3f/%.3f\n", label,
              code[0].bytes, code[1].bytes, code[2].bytes, code[3].bytes,
              samples[0][rounds/2], samples[1][rounds/2], samples[2][rounds/2],
              samples[3][rounds/2]);
}
int main(int argc, char**) {
  MixedFilter();
  ControlFlow();
  Correctness();
  TakenBranches();
  if (argc > 1) {
    Measure(0, 0xEEEEEEEE, "scalar");
    Measure(~0u, 0xEEEEEEEE, "vector");
    Measure(0x00FF00FF, 0xAAAAAAAA, "groups");
    Measure(0x0F0F0F0F, 0xEEEEEEEE, "joins");
    Measure(0x55555555, 0xEEEEEEEE, "switch");
    Measure(0xFF18FB07, 0xEEEEEEEE, "mixed");
  }
  puts("PASS FP modes: 4096 graphs, 16384 rounding and flag comparisons");
}
