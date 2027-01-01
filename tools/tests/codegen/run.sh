#!/bin/bash
# Run at the root of the matching Xenia checkout. See the README.
set -euo pipefail
umask 077
host=(-mavx -ffp-contract=off)
case "$(uname -s)" in
  Darwin) host+=(-arch x86_64); link=(-Wl,-dead_strip);;
  Linux) link=(-Wl,--gc-sections -pthread);;
  *) echo "Requires an x86-64 SysV host" >&2; exit 1;;
esac
here="$(cd "$(dirname "$0")" && pwd)"
output="${1:?Specify a new output directory}"
mkdir "$output"
test -f src/xenia/cpu/backend/x64/x64_guest_links.h
compiler=("${CXX:-clang++}" -std=c++20 -O1 -DXBYAK_ENABLE_OMITTED_OPERAND -I. -Isrc
          -Ithird_party/llvm/include -Ithird_party/fmt/include
          -DXE_ENABLE_ASSERTS=0 -DNDEBUG -ffunction-sections -fdata-sections
          -fvisibility=hidden "${host[@]}" -include "$here/settings.h")
sources=(src/xenia/base/arena.cc src/xenia/base/string_buffer.cc
         src/xenia/cpu/hir/*.cc src/xenia/cpu/compiler/compiler{,_pass}.cc
         src/xenia/cpu/compiler/passes/{control_flow_analysis_pass,control_flow_simplification_pass,context_promotion_pass,conditional_group_pass,simplification_pass,constant_propagation_pass,memory_sequence_combination_pass,dead_code_elimination_pass,register_allocation_pass,finalization_pass,conditional_group_subpass}.cc
         src/xenia/cpu/ppc/{ppc_hir_builder,ppc_emit_memory,ppc_emit_altivec}.cc
         third_party/fmt/src/format.cc "$here/stubs.cc")
objects=()
for unit in "${sources[@]}"; do
  stem=$(basename "$unit" .cc)
  object="$output/$stem.o"
  "${compiler[@]}" -c "$unit" -o "$object" >"$output/$stem.log" 2>&1
  objects+=("$object")
done
# Only the test file needs access to the frontend's instruction trace cursor.
"${compiler[@]}" -fno-access-control "$here/probe.cc" "${objects[@]}" \
    "${link[@]}" -o "$output/probe" >"$output/link.log" 2>&1
"$output/probe" | tee "$output/report.txt"
