// Released under the BSD license in LICENSE.
// No debugger, guest kernel, MMIO, tracing, host calls or clock.
#include <cstdlib>
#include "xenia/cpu/backend/x64/x64_backend.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/xex_module.h"
#include "xenia/base/clock.h"
#include "xenia/base/debugging.h"
#include "xenia/base/threading.h"
#include "xenia/base/logging.h"
namespace cvars {
int64_t max_stackpoints=0;
bool clock_no_scaling=false, clock_source_raw=false;
bool break_on_debugbreak=false, emit_inline_mmio_checks=false;
bool enable_host_guest_stack_synchronization=false;
bool emit_mmio_aware_stores_for_recorded_exception_addresses=true;
}
namespace xe {
[[noreturn]] void FatalError(const std::string_view) { std::abort(); }
namespace cpu::backend::x64 {
constexpr uint32_t mxcsr_table[8] = {
    0x1F80, 0x7F80, 0x5F80, 0x3F80, 0x9F80, 0xFF80, 0xDF80, 0xBF80,
};
}
namespace cpu {
InfoCacheFlags* XexModule::GetInstructionAddressFlags(uint32_t) {std::abort();}
uintptr_t GuestFunction::MapGuestAddressToMachineCode(uint32_t) const {std::abort();}
}
namespace debugging {
bool IsDebuggerAttached(){return false;}
void Break(){std::abort();}
void internal::DebugPrint(const char*){std::abort();}
}
void threading::MaybeYield(){std::abort();}
bool Clock::IsAnchored(){std::abort();}
std::pair<uint64_t,uint64_t> Clock::guest_tick_ratio(){std::abort();}
uint64_t Clock::QueryGuestTickCount(){std::abort();}
// Model the Windows address guard used by the selected memory emitters.
size_t lab_granularity=65536;
size_t memory::allocation_granularity(){return lab_granularity;}
} // namespace xe
void xe::logging::AppendLogLine(xe::LogLevel,char,std::string_view,unsigned){std::abort();}
