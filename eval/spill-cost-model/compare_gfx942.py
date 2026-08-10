#!/usr/bin/env python3
"""Compare the cost model on/off benchmark logs produced by gfx942_validate.sh.

Reports the mean change per shape across repetitions and flags anything that
moves by more than the run-to-run spread, so a real change is distinguishable
from noise.

Usage: compare_gfx942.py <results-dir>
"""

import glob
import os
import re
import sys

# aiter's benchmarks print a pandas frame: an index, the shape columns, then the
# metric last. Rows start with the integer index.
ROW = re.compile(r"^\s*(\d+)\s+(.*\S)\s+([-\d.]+)\s*$")
# The #4137 repro prints "<name>,<mean_ms>,<p50>,<min>,<max>" instead.
CSV_ROW = re.compile(r"^([A-Za-z_][\w]*),([\d.]+),")


def parse(path):
    rows = {}
    for line in open(path, errors="replace"):
        m = CSV_ROW.match(line)
        if m:
            rows[m.group(1)] = float(m.group(2))
            continue
        m = ROW.match(line)
        if not m:
            continue
        try:
            rows[" ".join(m.group(2).split())] = float(m.group(3))
        except ValueError:
            pass
    return rows


def main():
    outdir = sys.argv[1]
    benches = sorted({os.path.basename(p).rsplit("_cm", 1)[0] for p in glob.glob(os.path.join(outdir, "*_cm*_r*.txt"))})
    if not benches:
        print(f"no benchmark logs under {outdir}")
        return 1

    verdicts = []
    for bench in benches:
        runs = {}
        for cm in (0, 1):
            for rep in (1, 2):
                p = os.path.join(outdir, f"{bench}_cm{cm}_r{rep}.txt")
                if os.path.exists(p):
                    runs[(cm, rep)] = parse(p)
        if len(runs) < 4:
            print(f"\n{bench}: incomplete ({len(runs)}/4 runs)")
            continue

        shapes = set(runs[(0, 1)])
        for k in runs:
            shapes &= set(runs[k])
        if not shapes:
            print(f"\n{bench}: no comparable rows")
            continue

        # The repro reports milliseconds; aiter's benchmarks report throughput.
        lower_is_better = bench.startswith("issue")
        metric = "ms, lower is better" if lower_is_better else "throughput, higher is better"
        print(f"\n=== {bench} ({metric}) ===")
        print(f"{'shape':<40}{'off':>12}{'on':>12}{'change':>10}{'noise':>9}")
        moved = []
        for shape in sorted(shapes):
            off = [runs[(0, r)][shape] for r in (1, 2)]
            on = [runs[(1, r)][shape] for r in (1, 2)]
            mean_off = sum(off) / 2
            mean_on = sum(on) / 2
            if mean_off == 0:
                continue
            change = mean_on / mean_off - 1
            # Spread within a configuration bounds what counts as meaningful.
            noise = max(abs(off[0] - off[1]) / mean_off, abs(on[0] - on[1]) / mean_on)
            flag = "  <== moved" if abs(change) > max(3 * noise, 0.05) else ""
            print(f"{shape[:39]:<40}{mean_off:>12.2f}{mean_on:>12.2f}{change:>9.1%}{noise:>8.1%}{flag}")
            if flag:
                moved.append((shape, change))
        verdicts.append((bench, moved))

    print("\n=== verdict ===")
    for bench, moved in verdicts:
        if not moved:
            print(f"{bench}: no shape moved beyond noise")
        else:
            for shape, change in moved:
                print(f"{bench}: {shape} changed {change:+.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
