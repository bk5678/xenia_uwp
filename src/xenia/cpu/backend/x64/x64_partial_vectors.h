// Released under the BSD license in LICENSE.
#ifndef XENIA_CPU_BACKEND_X64_X64_PARTIAL_VECTORS_H_
#define XENIA_CPU_BACKEND_X64_X64_PARTIAL_VECTORS_H_

#include <cstdint>

#include "third_party/xbyak/xbyak/xbyak.h"

namespace xe::cpu::backend::x64::partial_vectors {

// Each instruction can see just sixteen byte offsets. Build the same masks
// as the generic PSHUFB paths at compile time. An index with bit 7 selects
// zero. All other indices address the same 16-byte aligned input.
struct alignas(16) Tables {
  uint8_t left[16][16]{};
  uint8_t right[16][16]{};
  uint8_t store[16][16]{};
  constexpr Tables() {
    for (unsigned offset = 0; offset < 16; ++offset) {
      for (unsigned i = 0; i < 16; ++i) {
        const unsigned j = (i ^ 3u) + offset;
        left[offset][i] = uint8_t(j < 16 ? j : 0x80);
        right[offset][i] = uint8_t(j >= 16 ? j - 16 : 0x80);
        store[offset][i] = uint8_t((i + 16 - offset) ^ 3u);
      }
    }
  }
};
static_assert(sizeof(Tables) == 3 * 16 * 16);

// The ordinary address calculation, including high memory and page offsets,
// has already placed the host address in RCX. Do not touch guest memory on
// an aligned LVR. In particular, it can be exactly one page past a buffer.
template <bool Right, typename Emitter, typename Base>
void Load(Emitter& e, Xbyak::Xmm dest, Base table) {
  Xbyak::Label done;
  if (Right) e.vpxor(dest, dest, dest);
  e.mov(e.eax, e.ecx);
  e.and_(e.eax, 15);
  if (Right) e.jz(done);
  e.and_(e.rcx, -16);
  e.shl(e.eax, 4);
  e.vmovdqa(e.xmm3, e.ptr[e.rcx]);
  e.vpshufb(dest, e.xmm3, e.ptr[e.rax + table + (Right ? 256u : 0u)]);
  if (Right) e.L(done);
}

// Stores ecx bytes from xmm0 to [rax] without touching adjacent bytes.
template <typename Emitter>
void WriteBytes(Emitter& e) {
  Xbyak::Label skip_8, skip_4, skip_2, done;

  e.vmovq(e.r8, e.xmm0);
  e.test(e.ecx, 8);
  e.jz(skip_8);
  e.mov(e.qword[e.rax], e.r8);
  e.add(e.rax, 8);
  e.vpextrq(e.r8, e.xmm0, 1);
  e.L(skip_8);

  e.test(e.ecx, 4);
  e.jz(skip_4);
  e.mov(e.dword[e.rax], e.r8d);
  e.add(e.rax, 4);
  e.shr(e.r8, 32);
  e.L(skip_4);

  e.test(e.ecx, 2);
  e.jz(skip_2);
  e.mov(e.word[e.rax], e.r8w);
  e.add(e.rax, 2);
  e.shr(e.r8, 16);
  e.L(skip_2);

  e.test(e.ecx, 1);
  e.jz(done);
  e.mov(e.byte[e.rax], e.r8b);
  e.L(done);
}

// STVR must write exactly the requested bytes. Keep the existing partial
// store emitter (8/4/2/1), even for unaligned or shared destinations.
// RAX is the already translated address. Never touch the adjacent bytes.
template <typename Emitter, typename Base>
void StoreRight(Emitter& e, Xbyak::Xmm source, Base table) {
  Xbyak::Label done;
  e.mov(e.ecx, e.eax);
  e.and_(e.ecx, 15);
  e.jz(done, Emitter::T_NEAR);
  e.and_(e.rax, -16);
  e.mov(e.edx, e.ecx);
  e.shl(e.edx, 4);
  e.vpshufb(e.xmm0, source, e.ptr[e.rdx + table + 512u]);
  WriteBytes(e);
  e.L(done);
}

}  // namespace xe::cpu::backend::x64::partial_vectors

#endif  // XENIA_CPU_BACKEND_X64_X64_PARTIAL_VECTORS_H_
