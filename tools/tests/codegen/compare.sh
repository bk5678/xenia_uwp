#!/bin/bash
# Run at the repository root. Use a fresh private output directory.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
output="${1:?Specify a new output directory}"
test ! -e "$output"
bash "$here/run.sh" "$output"
bash "$here/run_jit.sh" "$output"
# Run the host-independent mix, write-watch and one-shot checks too.
mkdir "$output/gameplay"
for name in guest_menu mixer_audit guest_cost voice_levels upload_survey geometry_windows render_signal render_queue write_locality stream_upload_window launch_once; do
  c++ -std=c++20 -O2 -I. -Isrc "tools/tests/${name}_test.cc" -o "$output/gameplay/$name"
  (cd "$output/gameplay" && "./$name" >"$name.log" && tail -n 1 "$name.log")
done
"$output/x64/jit" profile
for pass in 1 2 3; do
  "$output/x64/jit" bench >"$output/x64/pass-$pass.txt"
  "$output/x64/jit" modes >"$output/x64/modes-$pass.txt"
  "$output/x64/jit" vectors >"$output/x64/vectors-$pass.txt"
  "$output/x64/jit" mix >"$output/x64/mix-$pass.txt"
  grep -Fq "PASS mixed code placement guard" "$output/x64/mix-$pass.txt"
  "$output/x64/jit" words bench >"$output/x64/words-$pass.txt"
  "$output/x64/jit" spread >"$output/x64/spread-$pass.txt"
done
python3 -I -B "$here/report.py" "$output/x64/summary.csv" \
  "$output"/x64/pass-{1,2,3}.txt | tee "$output/x64/summary.txt"
# Compact, machine-readable results. A negative delta means less CPU time.
awk -F, 'NR > 1 {print "JIT_CASE", $1, $2, $3, $4, $5, $6, $7}' "$output/x64/summary.csv"
python3 -I -B "$here/modes.py" "$output"/x64/modes-{1,2,3}.txt | tee "$output/x64/modes.txt"
python3 -I -B "$here/modes.py" --vectors "$output"/x64/vectors-{1,2,3}.txt | tee "$output/x64/vectors.txt"
python3 -I -B "$here/mixed.py" "$output"/x64/mix-{1,2,3}.txt | tee "$output/x64/mix.txt"
python3 -I -B "$here/words.py" "$output"/x64/words-{1,2,3}.txt | tee "$output/x64/words.txt"
python3 -I -B "$here/spread.py" "$output"/x64/spread-{1,2,3}.txt | tee "$output/x64/spread.txt"
