"""Summarize three independent passes of the mixed x64 compiler test."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys

def read(path):
    table = {}
    doc = path.read_text()
    if ("PASS PPC policy plugins=1 writable=1 trim_stores=0" not in doc or
            "PASS memory policy 32 short groups byte-identical, 64 double and 96 single optimized" not in doc or
            "PASS Xenia Emit 480 code pairs, 432 changed, 30720 full state comparisons" not in doc or
            "PASS 7680 independent reference cases, both builds" not in doc):
        raise ValueError("Test output is incomplete")
    for line in doc.splitlines():
        if not line.startswith("timing "):
            continue
        _,name,movbe,width,variant,a,b = line.split()
        key=(name,int(movbe),int(width),int(variant))
        if key in table or min(float(a),float(b)) <= 0:
            raise ValueError("Invalid timing")
        table[key]=(float(a),float(b))
    if len(table)!=480:
        raise ValueError("Missing timings")
    return table

def summarize(files, output):
    rows = [read(path) for path in files]
    if len(rows)!=3:
        raise ValueError("Supply three passes")
    summary = defaultdict(list)
    with output.open("w",newline="") as stream:
        csvout=csv.writer(stream)
        csvout.writerow(["kernel","movbe","width","variant","base_ns","candidate_ns",
                         "change_pct","base_1","candidate_1","base_2","candidate_2",
                         "base_3","candidate_3"])
        for key in sorted(rows[0]):
            a,b=(statistics.median(trial[key][n] for trial in rows) for n in (0,1))
            change=round(100*(b/a-1),2)
            summary[key[0]].append(change)
            csvout.writerow([*key,a,b,change,*(val for trial in rows for val in trial[key])])
    print("Host x64 compiler test. Negative elapsed-time change is faster.")
    print("kernel cases median_percent min_percent max_percent over_3pct_slower")
    for name,deltas in summary.items():
        print(name,len(deltas),round(statistics.median(deltas),2),min(deltas),
              max(deltas),sum(x>3 for x in deltas))

if __name__=='__main__':
    summarize([Path(p) for p in sys.argv[2:]],Path(sys.argv[1]))
