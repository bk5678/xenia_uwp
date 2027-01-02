#!/bin/bash
# Standalone x64 compiler experiment. Run run.sh first with the same folder.
set -euo pipefail
umask 077
host=(-mavx -ffp-contract=off)
case "$(uname -s)" in
  Darwin) host+=(-arch x86_64); link=(-Wl,-dead_strip);;
  Linux) link=(-Wl,--gc-sections -pthread);;
  *) echo "Requires an x86-64 SysV host" >&2; exit 1;;
esac
here="$(cd "$(dirname "$0")" && pwd)"
src=src/xenia/cpu/backend/x64
hir="${1:?Specify the output directory from run.sh}"
test -f "$hir/report.txt"
out="$hir/x64"
mkdir "$out"
# The emitter normally requires an initialized Xenia backend and game.
# Adapt construction, constant addressing and the unsupported resolver.
# Emit, instruction selection and arithmetic are unchanged.
python3 -I -B - "$src" "$out" <<'PY'
from pathlib import Path
import sys
src, out = map(Path,sys.argv[1:])
s=(src/"x64_emitter.cc").read_text()
a=s.index("X64Emitter::X64Emitter(")
b=s.index("X64Emitter::~X64Emitter()",a)
ctor="""X64Emitter::X64Emitter(X64Backend*, XbyakAllocator*)
    : CodeGenerator(1024*1024), processor_(nullptr), backend_(nullptr),
      code_cache_(nullptr), allocator_(nullptr) {
  may_use_membase32_as_zero_reg_ = false;
}
"""
copy=s[:a]+ctor+s[b:]
# The process-level function resolver is unsupported by this isolated lab.
# A guest call requiring resolution will abort instead of returning fake data.
begin=copy.index("uint64_t ResolveFunction(void* raw_context, uint64_t target_address) {")
end=copy.index("void X64Emitter::Call(const hir::Instr* instr,",begin)
copy=copy[:begin]+"""uint64_t ResolveFunction(void*,uint64_t){ std::abort(); }
"""+copy[end:]
# macOS x86-64 places the image above 4 GiB. Pass the same immutable
# Xenia constant table via a reserved register in both versions.
begin=copy.index("Xbyak::Address X64Emitter::GetXmmConstPtr(XmmConst id)")
end=copy.index("// Implies possible StashXmm",begin)
copy=copy[:begin]+"""Xbyak::Address X64Emitter::GetXmmConstPtr(XmmConst id) {
  return ptr[rbp + static_cast<int>(id)*16];
}
extern "C" const void* HostTestXmmTable() {
  alignas(64) static unsigned char table[sizeof(xmm_consts)];
  std::memcpy(table,xmm_consts,sizeof(xmm_consts));
  return table;
}
"""+copy[end:]
# There is no guest kernel in the lab. Permit emitting the guard itself,
# but trap if an ordinary RAM test ever attempts to call into a device.
a=copy.index("void X64Emitter::CallNativeSafe(void* fn)")
b=copy.index("void X64Emitter::PassGuestLink(",a)
fragment=copy[a:b]
thunk="call(backend()->guest_to_host_thunk());"
assert fragment.count(thunk)==1
copy=copy[:a]+fragment.replace(thunk,"ud2();")+copy[b:]
p=out/"x64_emitter.cc"
if not p.exists() or p.read_text()!=copy: p.write_text(copy)
PY
flags=(-std=c++20 -O1 -DXBYAK_ENABLE_OMITTED_OPERAND -I. -Isrc
       -Ithird_party/llvm/include -Ithird_party/fmt/include
       -DXE_ENABLE_ASSERTS=0 -DNDEBUG -ffunction-sections -fdata-sections
       -fvisibility=hidden "${host[@]}" -include "$here/jit_settings.h")
"${CXX:-clang++}" "${flags[@]}" "$here/placement.cc" src/xenia/base/mutex.cc \
    "${link[@]}" -o "$out/placement" >"$out/placement.log" 2>&1
"$out/placement" | tee "$out/placement.txt"
# Force initial registration from a different translation unit first.
# Linking sequences.cc first masked the pre-main crash in packaged builds.
objects=()
for unit in "$out"/x64_emitter.cc "$src"/x64_seq{_memory,_control,_vector,uences}.cc "$src"/x64_tracers.cc; do
  stem=$(basename "$unit" .cc)
  object="$out/$stem.o"
  "${CXX:-clang++}" "${flags[@]}" -c "$unit" -o "$object" >"$out/$stem.log" 2>&1
  objects+=("$object")
done
"${CXX:-clang++}" "${flags[@]}" -fno-access-control "$here/jit.cc" "$here/jit_stubs.cc" \
    "${objects[@]}" "$hir"/*.o "${link[@]}" -o "$out/jit" >"$out/link.log" 2>&1
"$out/jit" | tee "$out/report.txt"
"$out/jit" full >"$out/full.txt"
grep -F "PASS PPC policy plugins=0 writable=0 trim_stores=1" "$out/full.txt"
"$out/jit" noelide >"$out/noelide.txt"
grep -F "PASS numeric guard elide_e0=0, inline_mmio=0, granularity=65536" "$out/noelide.txt"
"$out/jit" bases | tee "$out/bases.txt"
grep -Fq "PASS address policy 2560 pairs, 768 optimized, 1792 controls, 20480 states" "$out/bases.txt"
"$out/jit" words | tee "$out/words-check.txt"
grep -Fq "PASS integer streams 1296 pairs, 624 changed, 20736 normal, 6912 boundary references" "$out/words-check.txt"
