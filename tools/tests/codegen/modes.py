"""Validate and summarize three independent mode-stress runs."""
import statistics
import sys
from pathlib import Path


def read(path):
    results = {}
    text = Path(path).read_text()
    expected = "PASS Xenia mode stress 32 code pairs, 4096 full states, 512 reference cases"
    if expected not in text or "PASS mode policy 28 mixed functions byte-identical, 4 uniform optimized" not in text:
        raise ValueError("Mode checks did not finish")
    for line in text.splitlines():
        if line.startswith("mode "):
            _, group, edge, branch, before, after = line.split()
            key = int(group), int(edge), int(branch)
            if key in results or not (0 < float(before) < 1e9 and 0 < float(after) < 1e9):
                raise ValueError("Duplicate case or invalid time")
            results[key] = float(before), float(after)
    if results.keys() != {(i, v, r) for i in range(8) for v in range(4)
                          for r in (0, 5, 10, 15)}:
        raise ValueError("Missing stress cases")
    return results


if __name__ == "__main__":
    runs = [read(path) for path in sys.argv[1:]]
    if len(runs) != 3:
        raise ValueError("Supply three runs")
    for key in sorted(runs[0]):
        before, after = (statistics.median(run[key][i] for run in runs) for i in (0, 1))
        print("MODE_CASE", *key, before, after, round(100 * (after/before - 1), 2))
    print("PASS mode policy 28 mixed functions byte-identical, 4 uniform optimized")
    print("PASS Xenia mode stress 32 code pairs, 4096 full states, 512 reference cases")
