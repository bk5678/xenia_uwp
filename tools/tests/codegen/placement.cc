// Released under the BSD license in LICENSE.
// Exercise CodeCacheBase's real placement and lookup. Test backing arrays
// are already committed and never execute. Any host allocation is a failure.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include "xenia/cpu/backend/code_cache_base.h"

namespace xe::memory {
void* AllocFixed(void*,size_t,AllocationType,PageAccess) { std::abort(); }
bool DeallocFixed(void*,size_t,DeallocationType) { std::abort(); }
bool UnmapFileView(FileMappingHandle,void*,size_t) { std::abort(); }
void CloseFileMappingHandle(FileMappingHandle,const std::filesystem::path&) {
  std::abort();
}
}  // namespace xe::memory
namespace {
using namespace xe::cpu;
using namespace xe::cpu::backend;
void Check(bool result) { if (!result) std::abort(); }
constexpr size_t kCount = 4096;
struct Cache : CodeCacheBase<Cache> {
  static constexpr size_t capacity = 2*1024*1024;
  alignas(4096) std::array<uint8_t,capacity> writable;
  alignas(4096) std::array<uint8_t,capacity> readable;
  size_t expected = 0, unwind = 0, placed = 0;
  explicit Cache(bool separate) {
    generated_code_write_base_ = writable.data();
    generated_code_execute_base_ = separate ? readable.data() : writable.data();
    generated_code_commit_mark_ = capacity;
  }
  uintptr_t execute_base_address() const override {
    return reinterpret_cast<uintptr_t>(generated_code_execute_base_);
  }
  size_t total_size() const override { return capacity; }
  void* LookupUnwindInfo(uint64_t) override { return nullptr; }
  void FillCode(void* dest,size_t bytes) { std::memset(dest,0xCC,bytes); }
  void FlushCodeRange(void*,size_t) {}
  UnwindReservation RequestUnwindReservation(uint8_t* address) {
    Check(address==writable.data()+unwind);
    return {16,placed,address};
  }
  void PlaceCode(uint32_t,void* source,const EmitFunctionInfo& info,
                 void* entry,UnwindReservation reservation) {
    Check(entry == generated_code_execute_base_+expected);
    Check(reservation.table_slot==placed && reservation.data_size==16);
    Check(!std::memcmp(source,writable.data()+expected,info.code_size.total));
    for (unsigned i=0; i<16; ++i) Check(writable[unwind+i]==0xCC);
    ++placed;
  }
  void Test() {
    std::array<uint8_t,272> code{};
    std::array<uint64_t,kCount> ids{};
    std::array<uintptr_t,kCount> starts{};
    std::array<size_t,kCount> lengths{};
    size_t next=0, gaps=0;
    for (unsigned i=0; i<kCount; ++i) {
      EmitFunctionInfo info{};
      info.code_size.total = 1+((i*83)%code.size());
      info.align_mixed = (i%3)==1;
      lengths[i]=info.code_size.total;
      expected=info.align_mixed ? (next+31)&~size_t(31) : next;
      unwind=expected+((lengths[i]+15)&~size_t(15));
      Check(unwind+16 <= capacity);
      void *entry=nullptr,*bytes=nullptr;
      auto* fn=reinterpret_cast<GuestFunction*>(&ids[i]);
      PlaceGuestCode(0,code.data(),info,fn,entry,bytes);
      Check(bytes==writable.data()+expected);
      starts[i]=uintptr_t(entry);
      Check(starts[i]==execute_base_address()+expected);
      Check(!(starts[i] & (info.align_mixed ? 31u : 15u)));
      if (next!=expected) {
        for (size_t j=next; j<expected; ++j) Check(writable[j]==0xCC);
        ++gaps;
      }
      next=unwind+16;
      Check(generated_code_offset_==next);
    }
    unsigned errors=0, inside=0, spill=0;
    for (size_t i=0; i<kCount; ++i) {
      auto* fn=reinterpret_cast<GuestFunction*>(&ids[i]);
      if (LookupFunction(starts[i])!=fn) ++errors;
      if (LookupFunction(starts[i]+lengths[i]-1)!=fn) ++inside;
      if (i && starts[i]-16 == starts[i-1]+((lengths[i-1]+15)&~size_t(15))+16 &&
          LookupFunction(starts[i]-16)!=nullptr) ++spill;
    }
    std::printf("cache placed=%zu holes=%zu wrong_entry=%u wrong_inside=%u wrong_padding=%u\n",
                placed,gaps,errors,inside,spill);
    std::fflush(stdout);
    Check(placed==kCount && gaps && !errors && !inside && !spill);
  }
};
}  // namespace
int main() {
  for (bool separate : {false,true}) std::make_unique<Cache>(separate)->Test();
  std::puts("PASS cache placement 8192 entries, payloads, gaps and unwind reservations");
}
