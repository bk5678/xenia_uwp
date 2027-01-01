"""Retain paired, per-position measurements for each feature subset."""
from pathlib import Path
from statistics import median
import sys


def load(path):
    rows = {}
    data = Path(path).read_text()
    if "PASS mixed controls 672 pairs across 4 placements" not in data:
        raise ValueError("Incomplete feature sweep")
    for line in data.splitlines():
        if not line.startswith("mix "):
            continue
        _, kernel, movbe, n, v, mask, same, *times = line.split()
        k = kernel, int(movbe), int(n), int(v), int(mask)
        t = list(map(float,times))
        if (k in rows or len(t) != 8 or same not in ("0","1") or
                not all(0 < x < 1e6 for x in t)):
            raise ValueError("Invalid or duplicate mixed timings")
        rows[k] = int(same), t
    expected = {(q,m,n,v,i) for q in ("mixed-join","single") for m in (0,1)
                for n in range(3,9) for v in range(4) for i in range(1,8)}
    if set(rows) != expected:
        raise ValueError("Missing feature sweep")
    return rows


if __name__ == "__main__":
    runs = [load(s) for s in sys.argv[1:]]
    if len(runs) != 3:
        raise ValueError("Three runs required")
    for key in sorted(runs[0]):
        if len({r[key][0] for r in runs}) != 1:
            raise ValueError("Inconsistent instruction selection")
        times = [median(r[key][1][i] for r in runs) for i in range(8)]
        print("MIX_CASE",*key,runs[0][key][0],*times)
    print("PASS mixed controls 672 pairs across 4 placements")
