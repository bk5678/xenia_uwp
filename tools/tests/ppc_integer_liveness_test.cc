// Standalone regression test. Build with the project src, root and LLVM
// include directories, and C++20 enabled.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "xenia/cpu/ppc/ppc_integer_liveness.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>
using namespace xe::cpu::hir;
using xe::cpu::ppc::PPCContext;
namespace live = xe::cpu::ppc::integer_liveness;
constexpr int B = 26, N = 16;
struct Unit {
  Block block{};
  Label label{};
  Instr inst[N]{};
  OpcodeInfo code[N]{};
  Value inputs[N]{};
  Instr producer[N]{};
  int length = 0;
  Instr& push(Opcode op, unsigned flags = 0) {
    int j = length++;
    assert(j < N);
    auto& i = inst[j];
    code[j].num = op;
    code[j].flags = flags;
    i.opcode = &code[j];
    i.block = &block;
    if (j == 0) {
      block.instr_head = &i;
    } else {
      i.prev = &inst[j - 1];
      i.prev->next = &i;
    }
    block.instr_tail = &i;
    return i;
  }
  void access(int bit, bool store, int special = 0) {
    int j = length;
    auto& i = push(store ? OPCODE_STORE_CONTEXT : OPCODE_LOAD_CONTEXT);
    auto& v = inputs[j];
    v.type = bit >= 32 ? INT64_TYPE : INT8_TYPE;
    i.src1.offset = bit >= 32 ? offsetof(PPCContext, r) + 8 * (bit - 32) : bit;
    if (store) {
      i.src2.value = &v;
      if (special) {
        static OpcodeInfo load{OPCODE_LOAD, OPCODE_FLAG_MEMORY, OPCODE_SIG_V_V};
        producer[j].opcode = &load;
        v.def = &producer[j];
      } else {
        v.flags = VALUE_IS_CONSTANT;
      }
    } else {
      i.dest = &v;
      if (special) {
        v.type = INT32_TYPE;
      }
    }
  }
};
struct Graph {
  Unit u[B]{};
  void connect(int count) {
    for (int j = 0; j < count; j++) {
      u[j].label.block = &u[j].block;
      if (j) {
        u[j].block.prev = &u[j - 1].block;
        u[j - 1].block.next = &u[j].block;
      }
    }
  }
};
uint64_t removed = 0, stores = 0, branches = 0, observations = 0;
bool confirm(const Instr* source,
             const std::unordered_set<const Instr*>& cuts) {
  // Walk all possible futures from the eliminated write. Read, observation
  // or exit before a retained, exact-width overwrite is a failure.
  std::unordered_set<const Instr*> seen;
  std::vector<const Instr*> future{source->next};
  while (!future.empty()) {
    auto* i = future.back();
    future.pop_back();
    if (!i) {
      return false;
    }
    if (!seen.insert(i).second) {
      continue;
    }
    const auto op = i->opcode->num;
    if (op == OPCODE_BRANCH) {
      future.push_back(i->src1.label->block->instr_head);
      continue;
    }
    if (op == OPCODE_BRANCH_TRUE || op == OPCODE_BRANCH_FALSE) {
      future.push_back(i->src2.label->block->instr_head);
      branches++;
    } else if (op == OPCODE_STORE_CONTEXT) {
      if (i->src1.offset == source->src1.offset && !cuts.count(i)) {
        continue;
      }
    } else if (op == OPCODE_LOAD_CONTEXT) {
      uint64_t size = i->dest->type == INT8_TYPE    ? 1
                      : i->dest->type == INT32_TYPE ? 4
                                                    : 8;
      if (i->src1.offset <
              source->src1.offset +
                  (source->src2.value->type == INT8_TYPE ? 1 : 8) &&
          source->src1.offset < i->src1.offset + size) {
        return false;
      }
    } else if (op != OPCODE_SOURCE_OFFSET && op != OPCODE_NOP) {
      return false;
    }
    observations++;
    future.push_back(i->next);
  }
  return true;
}
void verify(Graph& g, int n, int expected = -1) {
  std::unordered_set<const Instr*> cuts;
  live::Run(&g.u[n - 1].block, [&](Instr* i) {
    assert(i->opcode->num == OPCODE_STORE_CONTEXT);
    assert(i->src2.value->IsConstant());
    assert(cuts.insert(i).second);
  });
  if (expected >= 0) {
    assert(int(cuts.size()) == expected);
  }
  for (auto* i : cuts) {
    assert(confirm(i, cuts));
    removed++;
  }
}
int main() {
  std::mt19937 rng(732350);
  for (int bit = 0; bit < 64; bit++) {
    for (int mode = 0; mode < 9; mode++) {
      Graph g;
      g.connect(3);
      auto& a = g.u[0];
      auto& b = g.u[1];
      auto& c = g.u[2];
      a.access(bit, true, mode == 3);
      a.push(OPCODE_BRANCH_TRUE).src2.label = &b.label;
      a.push(OPCODE_BRANCH).src1.label = &c.label;
      if (mode == 1) {
        b.access(bit, false);
      }
      if (mode == 2) {
        c.push(OPCODE_CALL, OPCODE_FLAG_VOLATILE);
      }
      if (mode == 4) {
        b.push(OPCODE_CONTEXT_BARRIER);
      }
      if (mode == 5) {
        c.push(OPCODE_STORE, OPCODE_FLAG_MEMORY);
      }
      if (mode == 6) {
        c.access(bit, false, 1);
      }
      if (mode == 7) {
        c.push(OPCODE_RESERVED_STORE);
      }
      if (mode != 8) {
        b.access(bit, true);
      }
      c.access(bit, true);
      b.push(OPCODE_RETURN, OPCODE_FLAG_VOLATILE);
      c.push(OPCODE_RETURN, OPCODE_FLAG_VOLATILE);
      verify(g, 3, mode == 0 ? 1 : 0);
    }
  }
  for (int k = 0; k < 62000; k++) {
    Graph g;
    int n = 2 + rng() % (B - 2);
    g.connect(n);
    int focus[5];
    for (int& q : focus) {
      q = rng() % 64;
    }
    for (int j = 0; j < n; j++) {
      auto& u = g.u[j];
      int count = 2 + rng() % (N - 5);
      for (int m = 0; m < count; m++) {
        int bit = rng() % 5 ? focus[rng() % 5] : rng() % 64;
        int kind = rng() % 35;
        if (kind < 17) {
          u.access(bit, true, kind == 0);
          stores++;
        } else if (kind < 25) {
          u.access(bit, false, kind == 18);
        } else if (kind == 25) {
          u.push(OPCODE_CALL, OPCODE_FLAG_VOLATILE);
        } else if (kind == 26) {
          u.push(OPCODE_LOAD, OPCODE_FLAG_MEMORY);
        } else if (kind == 27) {
          u.push(OPCODE_DELAY_EXECUTION);
        } else if (kind == 28) {
          u.push(OPCODE_RESERVED_LOAD);
        } else if (kind == 29) {
          u.push(OPCODE_LOAD_CLOCK);
        } else {
          u.push(OPCODE_SOURCE_OFFSET);
        }
      }
      if (rng() % 4 != 0) {
        u.push(rng() % 2 ? OPCODE_BRANCH_TRUE : OPCODE_BRANCH_FALSE,
               OPCODE_FLAG_VOLATILE)
            .src2.label = &g.u[rng() % n].label;
      }
      if (rng() % 3 == 0) {
        u.push(OPCODE_RETURN, OPCODE_FLAG_VOLATILE);
      } else {
        u.push(OPCODE_BRANCH).src1.label = &g.u[rng() % n].label;
      }
    }
    verify(g, n);
  }
  printf(
      "PASS 62576 graphs, %llu writes, independently proved %llu removals "
      "across %llu branch splits, %llu intermediate instructions\n",
      (unsigned long long)stores, (unsigned long long)removed,
      (unsigned long long)branches, (unsigned long long)observations);
}
