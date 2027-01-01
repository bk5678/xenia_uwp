"""Validate all integer shapes, including exactly unchanged controls."""
from pathlib import Path
from statistics import median
import sys


def load(path):
    rows = {}
    data = Path(path).read_text()
    if "PASS integer streams 1296 pairs, 624 changed, 20736 normal, 6912 boundary references" not in data:
        raise ValueError("Missing integer reference tests")
    for line in data.splitlines():
        if not line.startswith("word "):
            continue
        _, base, movbe, kind, width, layout, different, old, new, a, b = line.split()
        k = tuple(map(int,(base,movbe,kind,width,layout)))
        fixed = tuple(map(int,(different,old,new)))
        pair = float(a),float(b)
        if (k in rows or not all(0 < x < 1e6 for x in pair) or
                min(fixed[1:]) < 1 or fixed[0] not in (0,1) or
                (not fixed[0] and fixed[1] != fixed[2])):
            raise ValueError("Invalid integer timing or duplicate key")
        rows[k] = fixed, pair
    expected = {(b,m,k,n,v) for b in (1,3) for m in (0,1) for k in range(9)
                for n in (2,3,4,5,6,8) for v in range(4)}
    if set(rows) != expected:
        raise ValueError("Incomplete integer sweep")
    return rows


if __name__ == "__main__":
    runs = [load(s) for s in sys.argv[1:]]
    if len(runs) != 3:
        raise ValueError("Three runs required")
    unchanged = []
    for key in sorted(runs[0]):
        if len({r[key][0] for r in runs}) != 1:
            raise ValueError("Inconsistent integer selection")
        times = [median(r[key][1][i] for r in runs) for i in range(2)]
        change=round(100*(times[1]/times[0]-1),2)
        if not runs[0][key][0][0]:
            unchanged.append(change)
        print("WORD_CASE",*key,*runs[0][key][0],*times,change)
    if len(unchanged) != 432:
        raise ValueError(f"Control coverage changed: {len(unchanged)}")
    print("PASS integer controls",len(unchanged),"median",median(unchanged),
          "absolute p95", sorted(map(abs,unchanged))[410],
          "worst",max(map(abs,unchanged)))
    print("PASS integer timings 864 cases, 3 runs, 4 addresses")
