#!/usr/bin/env python3
"""Record the model's decision for every kernel a benchmark actually compiles.

`xarch_check.py` replays captured kernels through a fresh compile, which is the
right tool for asking what another arch would do but leaves room for the replay
to differ from the live path. This asks the same question with no replay: it
watches the compiles the benchmark itself performs and reports what the model
decided for each, so the two can be compared.

Usage: gfx942_live_decisions.py <bench.py> [bench args...]
"""

from __future__ import annotations

import os
import runpy
import sys


def main():
    script = sys.argv[1]
    argv = sys.argv[2:]

    import triton.compiler.compiler as tcc  # noqa: F401 - imported for its side effects on load order
    from triton.backends.amd import spill_cost_model as scm

    rows = []
    original = scm.select_best

    def watched(llvm_ir, kernel_name, compile_asm, default_asm, log=None):
        trace = []
        chosen = original(llvm_ir, kernel_name, compile_asm, default_asm, lambda l, s: trace.append((l, s)))
        if trace:
            default = trace[0][1]
            rows.append((kernel_name, default.occupancy, default.loop_spill_ops, default.loop_issue_slots,
                         default.spilling_dominates, chosen is not default_asm))
        return chosen

    scm.select_best = watched

    sys.argv = [script] + argv
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass
    finally:
        scm.select_best = original

    print(f"\n{len(rows)} kernels compiled live")
    print(f"{'kernel':<62}{'occ':>5}{'spills':>7}{'slots':>7}{'dom':>5}{'changed':>9}")
    for name, occ, spills, slots, dom, changed in rows:
        print(f"{name[:61]:<62}{occ:>5}{spills:>7}{slots:>7}{int(dom):>5}{int(changed):>9}")
    hits = sum(1 for r in rows if r[4])
    print(f"\n{hits} of {len(rows)} live kernels pass the dominance gate, "
          f"{sum(1 for r in rows if r[5])} rewritten")
    print("LIVE_DECISIONS_DONE")


if __name__ == "__main__":
    main()
