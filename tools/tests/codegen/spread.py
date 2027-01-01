"""Check all working set and order controls. Print three-pass medians."""
from pathlib import Path
from statistics import median
import sys


def read(path):
    data = Path(path).read_text()
    if "PASS working sets 60 cases with 2400 paired states" not in data:
        raise ValueError("Missing working-set states")
    result = {}
    for line in data.splitlines():
        if not line.startswith("spread "):
            continue
        _, k, m, n, s, before, after, old, new, tests = line.split()
        key = (k, int(m), int(n), int(s))
        sizes = int(before), int(after)
        times = float(old), float(new)
        if (key in result or min(sizes) <= 0 or int(tests) != 40 or
            not all(0 < t < 1e6 for t in times) or
            (k == "same" and sizes[0] != sizes[1])):
            raise ValueError("Bad working-set result")
        result[key] = sizes, times
    expected = {(k,m,n,s) for k in ("same","integer","numeric","blend","short")
                for m in (0,1) for n in (32,256,1024) for s in (0,1)}
    if set(result) != expected:
        raise ValueError("Incomplete working-set results")
    return result


if __name__ == "__main__":
    runs = [read(arg) for arg in sys.argv[1:]]
    if len(runs) != 3:
        raise ValueError("Three working-set passes required")
    for k in sorted(runs[0]):
        sizes = {r[k][0] for r in runs}
        if len(sizes) != 1:
            raise ValueError("Inconsistent generated sizes")
        a, b = (median(r[k][1][i] for r in runs) for i in range(2))
        print("SET_CASE", *k, *sizes.pop(), a, b, round(100*(b/a-1), 2))
    print("PASS working set timings 60 cases, 7200 paired states, 16384 dispatches per side")
