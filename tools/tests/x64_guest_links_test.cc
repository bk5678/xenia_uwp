// Released under the BSD license in LICENSE.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>

#include "xenia/cpu/backend/x64/x64_guest_links.h"

using namespace xe::cpu::hir;
namespace links = xe::cpu::backend::x64::guest_links;
constexpr size_t lr = offsetof(xe::cpu::ppc::PPCContext, lr);
static_assert(lr % 8 == 0);

struct Site {
  Block b{};
  Instr set{}, save{}, call{}, tail{};
  OpcodeInfo op[4]{};
  Value address{}, copy{};
  Site(uint32_t value, Opcode type) {
    op[0].num = OPCODE_SET_RETURN_ADDRESS;
    op[1].num = OPCODE_STORE_CONTEXT;
    op[2].num = type;
    op[3].num = OPCODE_CALL_INDIRECT;
    set.opcode = op;
    save.opcode = op + 1;
    call.opcode = op + 2;
    tail.opcode = op + 3;
    tail.flags = CALL_TAIL | CALL_POSSIBLE_RETURN;
    set.block = save.block = call.block = tail.block = &b;
    b.instr_head = &set;
    b.instr_tail = &tail;
    set.next = &save; save.prev = &set;
    save.next = &call; call.prev = &save;
    call.next = &tail; tail.prev = &call;
    address.set_constant(uint64_t(value));
    copy.set_constant(uint64_t(value));
    set.src1.value = &address;
    save.src1.offset = lr;
    save.src2.value = &copy;
  }
};

static void Reject() {
  Site tail(0x8000000C, OPCODE_CALL_INDIRECT);
  tail.b.instr_head = &tail.tail;
  tail.tail.prev = nullptr;
  bool no_readers = false;
  assert(!links::Count(&tail.b, &no_readers) && no_readers);
  tail.tail.flags = 0;
  assert(!links::Count(&tail.b, &no_readers) && !no_readers);
  tail.tail.flags = CALL_TAIL;
  assert(!links::Count(&tail.b, &no_readers) && no_readers);
  assert(!links::Count(nullptr, &no_readers) && !no_readers);
  for (Opcode op : {OPCODE_CALL, OPCODE_CALL_TRUE, OPCODE_CALL_INDIRECT,
                    OPCODE_CALL_INDIRECT_TRUE}) {
    for (unsigned v = 0; v < 18; ++v) {
      Site first(0x81234000, OPCODE_CALL);
      Site test(0x8FFFFF04, op);
      first.b.next = &test.b;
      test.b.prev = &first.b;
      bool leaf = true;
      assert(links::Count(&first.b, &leaf) == 2 && !leaf);
      switch (v) {
        case 0: test.tail.flags = 0; break;
        case 1: test.call.flags = CALL_TAIL; break;
        case 2: test.address.flags = 0; break;
        case 3: test.copy.flags = 0; break;
        case 4: test.address.type = INT32_TYPE; break;
        case 5: test.save.block = &first.b; break;
        case 6: test.call.block = &first.b; break;
        case 7: test.save.backend_flags = 1; break;
        case 8: test.set.flags = 1; break;
        case 9: test.save.src1.offset += 8; break;
        case 10: test.op[1].num = OPCODE_SOURCE_OFFSET; break;
        case 11: test.copy.constant.i64++; break;
        case 12: test.set.src1.value = nullptr; break;
        case 13: test.save.next = nullptr; break;
        case 14: test.call.prev = nullptr; break;
        case 15: test.op[2].num = OPCODE_CALL_EXTERN; break;
        case 16: test.address.set_constant(UINT64_MAX);
                 test.copy.set_constant(UINT64_MAX); break;
        case 17: test.set.backend_flags = 1; break;
      }
      leaf = true;
      assert(!links::Count(&first.b, &leaf) && !leaf);
    }
  }
}

using State = std::array<uint64_t, 512>;
static_assert(lr + 8 <= sizeof(State));
struct Program : Xbyak::CodeGenerator {
  using Fn = uint64_t (*)(State*, uint32_t, uint32_t);
  const Xbyak::Reg64& GetContextReg() const { return r10; }
  size_t bytes = 0;
  Fn Compile(const Site& site, bool direct, bool indirect, bool conditional,
             bool disturb, bool read_lr = true) {
    // Clang's function sanitizer reads eight bytes before indirect call
    // targets. Keep that probe in the mapping without shifting alignment.
    nop(64);
    const auto entry_point = getCurr<Fn>();
#ifdef _WIN32
    mov(r10, rcx);
    mov(r11d, edx);
#else
    mov(r10, rdi);
    mov(r11d, esi);
    mov(r8d, edx);
#endif
    constexpr uint32_t stack = 104;
    const uint32_t value = uint32_t(site.address.constant.i64);
    sub(rsp, stack);
    xor_(r9d, r9d);
    if (!direct) {
      xor_(eax, eax);
      mov(qword[rsp + 96], rax);
    }
    mov(qword[rsp + 88], r11);
    Xbyak::Label loop, callee, skip, fail;
    L(loop);
    const auto start = getSize();
    if (direct) {
      links::Save(*this, value);
    } else {
      mov(rax, uint64_t(value));
      mov(qword[rsp + 96], rax);
      if (value < 0x80000000u) mov(qword[r10 + lr], value);
      else {
        mov(dword[r10 + lr], value);
        mov(dword[r10 + lr + 4], 0);
      }
    }
    if (conditional) {
      mov(ecx, r8d);
      jrcxz(skip);
    }
    if (indirect) lea(rax, ptr[rip + callee]);
    if (disturb) mov(ecx, 0x7777);
    if (direct) links::Pass(*this, &site.call);
    else mov(rcx, qword[rsp + 96]);
    if (indirect) call(rax);
    else call(callee);
    L(skip);
    bytes = getSize() - start;
    dec(r11d);
    jnz(loop, T_NEAR);
    mov(rax, r9);
    add(rsp, stack);
    ret();
    L(callee);
    if (read_lr) {
      cmp(rcx, qword[r10 + lr]);
      jne(fail);
    }
    add(r9, rcx);
    ret();
    L(fail);
    ud2();
    ready();
    return entry_point;
  }
};
static double Time(Program::Fn fn, State& context, uint32_t value) {
  constexpr uint32_t count = 1000000;
  const auto start = std::chrono::steady_clock::now();
  const auto result = fn(&context, count, 1);
  const auto end = std::chrono::steady_clock::now();
  assert(result == uint64_t(value) * count);
  return std::chrono::duration<double, std::nano>(end - start).count() / count;
}

int main(int argc, char**) {
  Reject();
  std::mt19937_64 rng(91);
  uint32_t n = 0;
  for (bool conditional : {false, true}) {
    for (bool indirect : {false, true}) {
      for (bool disturb : {false, true}) {
        for (uint32_t value : {0u, 4u, 0x7ffffffcu, 0x80000000u,
                               0x82804004u, 0xfffffffcu, UINT32_MAX}) {
          const Opcode type = conditional
              ? (indirect ? OPCODE_CALL_INDIRECT_TRUE : OPCODE_CALL_TRUE)
              : (indirect ? OPCODE_CALL_INDIRECT : OPCODE_CALL);
          Site site(value, type);
          assert(links::Count(&site.b) == 1);
          Program a, b;
          auto old = a.Compile(site, false, indirect, conditional, disturb);
          auto now = b.Compile(site, true, indirect, conditional, disturb);
          State before{}, after{};
          for (unsigned trial = 0; trial < 1024; ++trial) {
            const uint32_t count = 1 + (rng() & 127);
            const uint32_t condition = trial & 1;
            before[lr / 8] = after[lr / 8] = rng();
            const uint64_t expected = conditional && !condition
                                          ? 0 : uint64_t(count) * value;
            const auto x = old(&before, count, condition);
            const auto y = now(&after, count, condition);
            assert(x == expected && x == y && after == before);
            assert(after[lr / 8] == value);
            ++n;
          }
          if (argc > 1 && !disturb && value == 0x82804004u) {
            for (bool read_lr : {false, true}) {
              Program legacy, direct;
              auto f = legacy.Compile(site, false, indirect, conditional, false,
                                      read_lr);
              auto g = direct.Compile(site, true, indirect, conditional, false,
                                      read_lr);
              std::array<double, 9> u{}, v{};
              for (unsigned j = 0; j < u.size(); ++j) {
                if (j & 1) {
                  u[j] = Time(f, before, value);
                  v[j] = Time(g, after, value);
                } else {
                  v[j] = Time(g, after, value);
                  u[j] = Time(f, before, value);
                }
              }
              std::sort(u.begin(), u.end());
              std::sort(v.begin(), v.end());
              std::printf("links indirect=%u conditional=%u read=%u body=%zu/%zu "
                          "ns=%.3f/%.3f\n", unsigned(indirect),
                          unsigned(conditional), unsigned(read_lr), legacy.bytes,
                          direct.bytes, u[4], v[4]);
            }
          }
        }
      }
    }
  }
  std::printf("PASS guest links %u executions, 72 refusals\n", n);
}
