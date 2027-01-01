"""Summarize three independent passes of the mixed x64 compiler test."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys

def read(path):
    table, sites = {}, {}
    doc = path.read_text()
    if ("PASS numeric guard elide_e0=1, inline_mmio=0, granularity=65536" not in doc or
            "PASS PPC policy plugins=1 writable=1 trim_stores=0" not in doc or
            "PASS memory policy 32 short groups byte-identical, 64 double and 96 single optimized" not in doc or
            "PASS Xenia Emit 480 code pairs, 432 changed, 30720 full state comparisons" not in doc or
            "PASS 7680 independent reference cases, both builds" not in doc):
        raise ValueError("Test output is incomplete")
    for line in doc.splitlines():
        if line.startswith("sites "):
            _, name, movbe, width, variant, same, *values = line.split()
            key = name, int(movbe), int(width), int(variant)
            original = name in ("lfd","stfd","single") and int(width) < 5
            if key in sites or (same != str(int(original))) or len(values)!=8:
                raise ValueError("Invalid paired placement or control")
            entries = list(map(float,values))
            if not all(0 < v < 1e6 for v in entries):
                raise ValueError("Invalid placement measurement")
            sites[key] = [statistics.mean(entries[:4]), statistics.mean(entries[4:])]
        if not line.startswith("timing "):
            continue
        _,name,movbe,width,variant,a,b = line.split()
        key=(name,int(movbe),int(width),int(variant))
        if key in table or min(float(a),float(b)) <= 0:
            raise ValueError("Invalid timing")
        table[key]=(float(a),float(b))
    if len(table)!=480 or table.keys()!=sites.keys():
        raise ValueError("Missing timings or address controls")
    for k in table:
        if any(abs(x-y)>0.00006 for x,y in zip(table[k],sites[k])):
            raise ValueError("Timing does not match the four paired addresses")
    return table

def summarize(files, output):
    rows = [read(path) for path in files]
    if len(rows)!=3:
        raise ValueError("Supply three passes")
    summary = defaultdict(list)
    controls, changed = [], []
    with output.open("w",newline="") as stream:
        csvout=csv.writer(stream)
        csvout.writerow(["kernel","movbe","width","variant","base_ns","candidate_ns",
                         "change_pct","base_1","candidate_1","base_2","candidate_2",
                         "base_3","candidate_3"])
        for key in sorted(rows[0]):
            a,b=(statistics.median(trial[key][n] for trial in rows) for n in (0,1))
            change=round(100*(b/a-1),2)
            identical = key[0] in ("lfd", "stfd", "single") and key[2] < 5
            (controls if identical else changed).append(change)
            summary[key[0]].append(change)
            csvout.writerow([*key,a,b,change,*(val for trial in rows for val in trial[key])])
    if (len(controls),len(changed))!=(48,432):
        raise ValueError("Control count")
    print("PASS paired placement, four common addresses, 432 changed, 48 controls")
    print("PASS placement controls median", round(statistics.median(controls),2),
          "percent, worst absolute", max(map(abs,controls)))
    print("Host x64 compiler test. Negative elapsed-time change is faster.")
    print("kernel cases median_percent min_percent max_percent over_3pct_slower")
    for name,deltas in summary.items():
        print(name,len(deltas),round(statistics.median(deltas),2),min(deltas),
              max(deltas),sum(x>3 for x in deltas))

if __name__=='__main__':
    summarize([Path(p) for p in sys.argv[2:]],Path(sys.argv[1]))
