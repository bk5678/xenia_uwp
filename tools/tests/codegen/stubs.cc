// Released under the BSD license in LICENSE.
// No processor or guest memory is required for dynamic HIR. Stop if anything tries to use them.
#include "xenia/cpu/processor.h"
#include "xenia/base/logging.h"
#include "xenia/memory.h"
namespace xe {
cpu::Function* cpu::Processor::LookupFunction(uint32_t) {std::abort();}
cpu::MMIORange* Memory::LookupVirtualMappedRange(uint32_t) {std::abort();}
bool BaseHeap::QueryProtect(uint32_t,uint32_t*) {std::abort();}
const BaseHeap* Memory::LookupHeap(uint32_t) const {std::abort();}
namespace logging {
bool ShouldLog(LogLevel,unsigned) {return false;}
std::pair<char*,size_t> internal::GetThreadBuffer(){std::abort();}
void internal::AppendLogLine(LogLevel,char,size_t){std::abort();}
}
}
