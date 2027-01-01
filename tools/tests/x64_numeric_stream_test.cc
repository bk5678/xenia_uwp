// Standalone post-RA and x86-64 execution checks. No guest executable.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include "third_party/xbyak/xbyak/xbyak_util.h"
#include "xenia/cpu/backend/x64/x64_numeric_stream.h"
#include "xenia/cpu/backend/x64/x64_scalar_folds.h"

using namespace xe::cpu::hir;
namespace ns = xe::cpu::backend::x64::numeric_stream;
namespace sf = xe::cpu::backend::x64::scalar_folds;
using Context = xe::cpu::ppc::PPCContext;
constexpr uint32_t kFpr = uint32_t(offsetof(Context, f));
constexpr unsigned kCount = 5;

struct Node {
  OpcodeInfo info{};
  Instr i{};
  Value v{};
  Value::Use use{};
  Value::Use second{};
  Node(Opcode code, TypeName type, unsigned index = 0) {
    info.num = code;
    i.opcode = &info;
    i.dest = &v;
    v.type = type;
    v.reg.index = index;
    v.def = &i;
  }
  void Use(Node& consumer, int input = 1) {
    use.instr = &consumer.i;
    v.use_head = &use;
    if (input == 1) consumer.i.src1.value = &v;
    else consumer.i.src2.value = &v;
  }
};

// Construct the ordinary add -> swapped memory op -> cast -> optional
// conversion -> context shape, and the corresponding stores. The private
// add can alias the address register only at its final use.
struct Group {
  std::deque<Node> nodes;
  Node input{OPCODE_LOAD_CONTEXT, INT64_TYPE};
  Value offsets[kCount]{};
  Node *sum[kCount]{}, *mem[kCount], *fp[kCount], *convert[kCount]{};
  Node *marker[kCount], *context[kCount];
  Node& Add(Opcode code, TypeName type = INT64_TYPE, unsigned index = 0) {
    auto* prev = nodes.empty() ? nullptr : &nodes.back().i;
    auto& n = nodes.emplace_back(code, type, index);
    if (prev) {
      prev->next = &n.i;
      n.i.prev = prev;
    }
    return n;
  }
  Group(bool write, bool single, bool direct, bool reverse = false,
        bool overlap = false, bool separate = false) {
    for (unsigned j = 0; j < kCount; ++j) {
      int lane = reverse ? 4 - int(j) : int(j);
      int d = (lane - 2) * (single ? 4 : 8);
      if (overlap && j == 1) d = -1;
      marker[j] = &Add(OPCODE_SOURCE_OFFSET);
      marker[j]->i.src1.offset = 4 * j;
      if (d) {
        auto& a = Add(d > 0 ? OPCODE_ADD : OPCODE_SUB, INT64_TYPE, 1);
        sum[j] = &a;
        a.i.src1.value = &input.v;
        offsets[j].set_constant(int64_t(std::abs(d)));
        a.i.src2.value = &offsets[j];
      }
      const unsigned idx = j & 1;
      if (write) {
        auto& load = Add(OPCODE_LOAD_CONTEXT, FLOAT64_TYPE, idx);
        context[j] = fp[j] = &load;
        load.i.src1.offset = kFpr + j * 8;
        Node* source = &load;
        if (single) {
          auto& cvt = Add(OPCODE_CONVERT, FLOAT32_TYPE, idx);
          cvt.i.flags = j & 1 ? ROUND_DYNAMIC : ROUND_TO_ZERO;
          load.Use(cvt);
          source = convert[j] = &cvt;
        }
        auto& cast = Add(OPCODE_CAST, single ? INT32_TYPE : INT64_TYPE, 2);
        source->Use(cast);
        Node* raw = &cast;
        if (separate) {
          raw = &Add(OPCODE_BYTE_SWAP, cast.v.type, 2);
          cast.Use(*raw);
        }
        mem[j] = &Add(OPCODE_STORE);
        raw->Use(*mem[j], 2);
      } else {
        auto& read = Add(OPCODE_LOAD, single ? INT32_TYPE : INT64_TYPE, 2);
        mem[j] = &read;
        Node* raw = &read;
        if (separate) {
          raw = &Add(OPCODE_BYTE_SWAP, read.v.type, 2);
          read.Use(*raw);
        }
        Node* result =
            &Add(OPCODE_CAST, single ? FLOAT32_TYPE : FLOAT64_TYPE, idx);
        raw->Use(*result);
        if (single) {
          auto& cvt = Add(OPCODE_CONVERT, FLOAT64_TYPE, idx);
          cvt.i.flags = j & 1 ? ROUND_DYNAMIC : ROUND_TO_ZERO;
          result->Use(cvt);
          result = convert[j] = &cvt;
        }
        fp[j] = result;
        auto& store = Add(OPCODE_STORE_CONTEXT);
        result->Use(store, 2);
        store.i.src1.offset = kFpr + j * 8;
        context[j] = &store;
      }
      mem[j]->i.flags = separate ? 0 : LOAD_STORE_BYTE_SWAP;
      if (sum[j]) sum[j]->Use(*mem[j]);
      else mem[j]->i.src1.value = &input.v;
      if (!direct) {
        fp[j]->second.instr = &marker[j]->i;
        fp[j]->use.next = &fp[j]->second;
      }
    }
  }
  bool Collect(ns::Run& run, const Instr* device = nullptr) {
    return run.Plan(marker[0]->i.next, 7, 12,
                    [&](const Instr* i) { return i == device; });
  }
};

// The generated ABI uses only volatile registers on Windows and SysV.
// R8 = guest base, R9D = iterations, R10 = context, R11 = virtual base.
struct Emitter : Xbyak::CodeGenerator {
  static constexpr unsigned XMM_COUNT = 12;
  using Callback = std::function<void(Emitter&, Xbyak::Label&)>;
  using Fn = void (*)(uint64_t, void*, void*, unsigned);
  std::deque<Xbyak::Label> labels;
  std::deque<std::pair<Callback, Xbyak::Label>> tails;
  std::vector<size_t> markers;
  size_t bytes, total;
  Xbyak::Reg64 GetContextReg() const { return r10; }
  Xbyak::Reg64 GetMembaseReg() const { return r11; }
  static void SetupReg(const Value* v, Xbyak::Reg64& r) {
    assert(v->reg.index == 0);
    r = Xbyak::Reg64(8);
  }
  static void SetupReg(const Value* v, Xbyak::Xmm& r) {
    assert(uint32_t(v->reg.index) < 2);
    r = Xbyak::Xmm(4 + v->reg.index);
  }
  void MarkSourceOffset(const Instr* i) {
    assert(i && i->opcode->num == OPCODE_SOURCE_OFFSET);
    markers.push_back(i->src1.offset);
  }
  Xbyak::Label& NewCachedLabel() {
    labels.emplace_back();
    return labels.back();
  }
  Xbyak::Label& AddToTail(Callback cb) {
    tails.emplace_back(cb, Xbyak::Label());
    return tails.back().second;
  }

  // Per-access reference, including the existing scalar emitter's NaN
  // handling. No call to the new window arithmetic or float conversion.
  void Reference(const ns::Run& run, const Group& g, bool movbe) {
    for (unsigned i = 0; i < run.count; ++i) {
      const auto& lane = run.lanes[i];
      Xbyak::Xmm fp;
      SetupReg(lane.fp, fp);
      const auto slot = qword[r10 + kFpr + 8 * i];
      if (lane.write) {
        vmovsd(fp, slot);
        if (lane.single) {
          assert(sf::TryFloat(*this, &g.convert[i]->i, [] {}));
          vmovd(eax, fp);
        } else vmovq(rax, fp);
      }
      lea(edx, ptr[r8 + lane.displacement]);
      cmp(edx, r10d);
      auto& done = NewCachedLabel();
      auto& high = AddToTail([&done](Emitter& h, Xbyak::Label& label) {
        h.L(label);
        h.add(h.edx, 4096);
        h.jmp(done, h.T_NEAR);
      });
      jae(high, T_NEAR);
      L(done);
      auto address = r11 + rdx;
      if (lane.write) {
        if (lane.single) {
          if (movbe) this->movbe(dword[address], eax);
          else { bswap(eax); mov(dword[address], eax); }
        } else if (movbe) this->movbe(qword[address], rax);
        else { bswap(rax); mov(qword[address], rax); }
      } else {
        if (lane.single) {
          if (movbe) this->movbe(eax, dword[address]);
          else { mov(eax, dword[address]); bswap(eax); }
          vmovd(fp, eax);
          assert(sf::TryFloat(*this, &g.convert[i]->i, [] {}));
        } else {
          if (movbe) this->movbe(rax, qword[address]);
          else { mov(rax, qword[address]); bswap(rax); }
          vmovq(fp, rax);
        }
        vmovsd(slot, fp);
      }
    }
  }

  Fn Compile(const ns::Run& run, const Group& g, bool movbe, bool reference) {
    // Clang's function sanitizer reads eight bytes before indirect call
    // targets. Keep that probe in the mapping without shifting alignment.
    nop(64);
    const auto entry_point = getCurr<Fn>();
#ifdef _WIN32
    mov(r11, r8);
    mov(r10, rdx);
    mov(r8, rcx);
#else
    mov(r8, rdi);
    mov(r10, rsi);
    mov(r11, rdx);
    mov(r9d, ecx);
#endif
    Xbyak::Label repeat;
    L(repeat);
    const size_t start = getSize();
    if (reference) Reference(run, g, movbe);
    else ns::Emit(*this, run, movbe, [](Emitter& h) { h.add(h.edx, 4096); });
    bytes = getSize() - start;
    dec(r9d);
    jnz(repeat, T_NEAR);
    ret();
    for (auto& [cb, label] : tails) cb(*this, label);
    total = getSize() - start;
    ready();
    return entry_point;
  }
};

// Reserve an address space without committing it. Only the first and
// last 64 KiB, an unaligned-access guard and a threshold window are used.
class Space {
 public:
  static constexpr size_t bytes = size_t(1) << 32;
  static constexpr size_t granule = 65536;
  uint8_t* mem;
  std::vector<uint8_t> storage = std::vector<uint8_t>(granule * 5);
  uint8_t* ctx;
  uint32_t split;
  Space() {
#ifdef _WIN32
    mem = static_cast<uint8_t*>(VirtualAlloc(
        nullptr, bytes + granule, MEM_RESERVE, PAGE_NOACCESS));
    assert(mem);
#else
    mem = static_cast<uint8_t*>(mmap(
        nullptr, bytes + granule, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0));
    assert(mem != MAP_FAILED);
#endif
    ctx = storage.data();
    for (;;) {
      split = uint32_t(uintptr_t(ctx));
      if (split >= 2 * granule && split < bytes - 2 * granule) break;
      ctx += granule;
    }
    Commit(mem, granule);
    // Keep trailing bytes for unaligned scalar operations whose starting
    // address has been corrected to the very last bytes of guest space.
    Commit(mem + bytes - granule, 2 * granule);
    Commit(mem + (split & ~uint32_t(granule - 1)) - granule, 3 * granule);
  }
  void Commit(void* p, size_t length) {
#ifdef _WIN32
    assert(VirtualAlloc(p, length, MEM_COMMIT, PAGE_READWRITE) == p);
#else
    assert(mprotect(p, length, PROT_READ | PROT_WRITE) == 0);
#endif
  }
  ~Space() {
#ifdef _WIN32
    assert(VirtualFree(mem, 0, MEM_RELEASE));
#else
    assert(!munmap(mem, bytes + granule));
#endif
  }
  uint32_t Correct(uint32_t x) const { return x >= split ? x + 4096 : x; }
};

void Reject() {
  ns::Run r{};
  for (bool store : {false, true}) {
    for (bool single : {false, true}) {
      Group split(store, single, false, false, false, true);
      assert(split.Collect(r) && r.count == kCount);
      auto* swap = store ? split.mem[1]->i.prev : split.mem[1]->i.next;
      assert(swap->opcode->num == OPCODE_BYTE_SWAP);
      swap->backend_flags = 1;
      assert(!split.Collect(r));
      swap->backend_flags = 0;
      split.mem[1]->i.flags = LOAD_STORE_BYTE_SWAP;
      assert(!split.Collect(r));
      Group g(store, single, false);
      assert(g.Collect(r) && r.count == kCount);
      assert(!g.Collect(r, &g.mem[0]->i));
      assert(!g.Collect(r, &g.mem[1]->i));
      assert(g.Collect(r, &g.mem[3]->i) && r.count == 3);
      g.sum[1]->use.next = &g.sum[1]->second;
      assert(!g.Collect(r));
      g.sum[1]->use.next = nullptr;
      g.marker[1]->i.flags = 1;
      assert(!g.Collect(r));
      g.marker[1]->i.flags = 0;
      g.sum[1]->i.src1.value = &g.sum[0]->v;
      assert(!g.Collect(r));
      g.sum[1]->i.src1.value = &g.input.v;
      g.mem[1]->i.flags = 0;
      assert(!g.Collect(r));
      g.mem[1]->i.flags = LOAD_STORE_BYTE_SWAP;
      g.mem[1]->i.backend_flags = 1;
      assert(!g.Collect(r));
      g.mem[1]->i.backend_flags = 0;
      g.offsets[0].set_constant(int64_t(65536));
      assert(!g.Collect(r));
      g.offsets[0].set_constant(int64_t(16));
      g.fp[0]->v.reg.index = 13;
      assert(!g.Collect(r));
      g.fp[0]->v.reg.index = 0;
      if (single) {
        g.convert[1]->i.flags = ROUND_TO_NEAREST;
        assert(!g.Collect(r));
      }
    }
  }
}

double Time(Emitter::Fn fun, Space& s) {
  constexpr unsigned iterations = 250000;
  const auto t = std::chrono::steady_clock::now();
  fun(8192, s.ctx, s.mem, iterations);
  return std::chrono::duration<double, std::nano>(
      std::chrono::steady_clock::now() - t).count() / iterations;
}

uint32_t Check(Space& s, bool store, bool single, bool direct, bool reverse,
               bool overlap, bool movbe, bool bench) {
  Group g(store, single, direct, reverse, overlap, !movbe);
  ns::Run run{};
  assert(g.Collect(run) && run.count == kCount);
  for (unsigned i = 0; i < run.count; ++i) {
    const auto& a = run.lanes[i];
    assert(a.single == single && a.write == store &&
           a.direct == (!single && direct));
  }
  Emitter before, after;
  auto reference = before.Compile(run, g, movbe, true);
  auto test = after.Compile(run, g, movbe, false);
  // The original emitter marked the first access. Both the mainline and
  // the rare boundary fallback must retain guest PCs for all subsequent ops.
  assert(after.markers.size() == kCount * 2 - 1);
  for (unsigned i = 0; i < after.markers.size(); ++i) {
    assert(after.markers[i] == ((i + 1) % kCount) * 4);
  }
  constexpr uint64_t wide[] = {
      0, 1, 0x8000000000000000ull, 0x3FF0000000000000ull, 0x7FF0000000000000ull,
      0xFFF0000000000000ull, 0x7FF0000000100101ull, 0x7FF8000000001000ull,
      0xFFF1111111111111ull, 0xFFFFFFFFFFFFFFFFull, 0x3FEFFFFFAFFFFFFFull};
  constexpr uint32_t narrow[] = {
      0, 1, 0x80000000u, 0x3F800000u, 0x7F800000u, 0xFF800000u,
      0x7F800004u, 0x7FC01000u, 0xFF811111u, 0xFFFFFFFFu, 0x3F7FFFFFu};
  std::mt19937_64 gen(5581);
  const unsigned saved = _mm_getcsr();
  const unsigned width = single ? 4 : 8;
  uint32_t checks = 0;
  for (uint32_t address : {8192u, 8195u, s.split - 32768u, s.split - 1,
                           s.split, s.split + 7, s.split + 16000,
                           0xFFFF9000u, 0xFFFFEFFEu, 0xFFFFF000u,
                           0xFFFFF001u, 0xFFFFFFFCu, 1u}) {
    // Cover nonzero high halves of effective addresses as well.
    const uint64_t base = 0xABCDEF1200000000ull | address;
    uint32_t pos[kCount];
    for (unsigned k = 0; k < kCount; ++k)
      pos[k] = s.Correct(address + run.lanes[k].displacement);
    for (unsigned n = 0; n < 384; ++n) {
      std::array<uint64_t, kCount + 2> ctx{}, expected{};
      for (auto& f : ctx) f = n < 11 ? wide[n] : gen();
      std::memcpy(s.ctx + kFpr - 8, ctx.data(), sizeof(ctx));
      for (unsigned j = 0; j < kCount; ++j) {
        auto* p = s.mem + pos[j];
        const uint64_t bits = n < 11 ? (single ? narrow[n] : wide[n]) : gen();
        for (unsigned b = 0; b < width; ++b)
          p[b] = uint8_t(bits >> ((width - b - 1) * 8));
      }
      std::array<uint64_t, kCount> original{}, output{};
      for (unsigned k = 0; k < kCount; ++k)
        std::memcpy(&original[k], s.mem + pos[k], width);
      const unsigned flags = 0x1F80u | ((n & 3) << 13) |
                             ((n & 4) ? 0x8040u : 0u);
      _mm_setcsr(flags);
      reference(base, s.ctx, s.mem, 1);
      const unsigned status = _mm_getcsr();
      std::memcpy(expected.data(), s.ctx + kFpr - 8, sizeof(expected));
      for (unsigned k = 0; k < kCount; ++k)
        std::memcpy(&output[k], s.mem + pos[k], width);
      std::memcpy(s.ctx + kFpr - 8, ctx.data(), sizeof(ctx));
      for (unsigned k = 0; k < kCount; ++k)
        std::memcpy(s.mem + pos[k], &original[k], width);
      _mm_setcsr(flags);
      test(base, s.ctx, s.mem, 1);
      const unsigned actual = _mm_getcsr();
      _mm_setcsr(saved);
      assert(actual == status);
      assert(!std::memcmp(s.ctx + kFpr - 8, expected.data(), sizeof(expected)));
      for (unsigned k = 0; k < kCount; ++k)
        assert(!std::memcmp(s.mem + pos[k], &output[k], width));
      ++checks;
    }
  }
  if (bench && !reverse && !overlap && direct) {
    std::memset(s.ctx + kFpr, 0, 8 * kCount);
    std::memset(s.mem + 8128, 0, 128);
    std::array<double, 7> a, b;
    for (unsigned i = 0; i < a.size(); ++i) {
      if (i & 1) { a[i] = Time(reference, s); b[i] = Time(test, s); }
      else { b[i] = Time(test, s); a[i] = Time(reference, s); }
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::printf("%s%u movbe=%d body %zu/%zu total %zu/%zu ns %.2f/%.2f\n",
                store ? "store" : "load", width * 8, int(movbe), before.bytes,
                after.bytes, before.total, after.total, a[3], b[3]);
  }
  return checks;
}

int main(int argc, char**) {
  Reject();
  Space space;
  unsigned checks = 0;
  const Xbyak::util::Cpu cpu;
  for (bool movbe : {false, true}) {
    if (movbe && !cpu.has(Xbyak::util::Cpu::tMOVBE)) continue;
    for (bool store : {false, true})
      for (bool single : {false, true})
        for (bool direct : {false, true})
          for (bool reverse : {false, true})
            for (bool overlap : {false, true})
              checks += Check(space, store, single, direct, reverse, overlap,
                              movbe, argc > 1);
  }
  std::printf("numeric streams: %u five-access groups matched\n", checks);
}
