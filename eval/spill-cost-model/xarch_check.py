#!/usr/bin/env python3
"""Ask what the AMD spill cost model does on an arch the node does not have.

Compilation is host-side, so a kernel can be built for any gfx target even
without the device. This runs a driver script normally, captures every
ASTSource that Triton compiles along the way, then recompiles each one for the
requested archs and records what the cost model decided.

Usage: xarch_check.py <out.csv> <driver.py> [driver args...]
"""

import csv
import os
import runpy
import sys

ARCHS = tuple(os.environ.get("XARCH_ARCHS", "gfx950,gfx942").split(","))

# JITFunction passes the *fully populated* HIPOptions of the arch it is running
# on, so replaying that dict against another arch would pin this arch's fp8 and
# dot-precision settings onto it and compile code neither arch would ever emit.
# Dropping the fields HIPBackend.parse_options derives from the target lets each
# arch supply its own, while the launch config the kernel asked for carries over.
ARCH_DERIVED_OPTIONS = (
    "arch",
    "backend_name",
    "supported_fp8_dtypes",
    "deprecated_fp8_dot_operand_dtypes",
    "allowed_dot_input_precisions",
)

FIELDS = [
    "kernel", "arch", "occupancy", "loop_spills", "loop_slots", "default_cost", "spilling_dominates", "winner",
    "chosen_cost", "changed", "status"
]


def main():
    out_csv = sys.argv[1]
    script = sys.argv[2]
    argv = sys.argv[3:]

    import triton
    import triton.compiler
    import triton.compiler.compiler as tcc
    from triton.backends.compiler import GPUTarget
    from triton.backends.amd import spill_cost_model as scm

    captured = []
    real_compile = tcc.compile

    def capture(src, target=None, options=None, **kw):
        captured.append((src, dict(options or {})))
        return real_compile(src, target=target, options=options, **kw)

    # JITFunction binds `self.compile` from the `triton.compiler` package the
    # first time a kernel is called, so that name has to be patched too.
    patch_sites = [(tcc, "compile"), (triton.compiler, "compile"), (triton, "compile")]
    for mod, attr in patch_sites:
        setattr(mod, attr, capture)

    sys.argv = [script] + argv
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass
    finally:
        for mod, attr in patch_sites:
            setattr(mod, attr, real_compile)

    print(f"\ncaptured {len(captured)} compilations; replaying per arch", flush=True)

    decisions = {}
    original = scm.select_best

    def patched(llvm_ir, kernel_name, compile_asm, default_asm, log=None):
        seen = []
        chosen = original(llvm_ir, kernel_name, compile_asm, default_asm, lambda l, s: seen.append((l, s)))
        if seen:
            decisions[kernel_name] = (seen, chosen is not default_asm, scm.analyze(chosen))
        return chosen

    scm.select_best = patched

    rows = []
    for src, options in captured:
        for key in ARCH_DERIVED_OPTIONS:
            options.pop(key, None)
        for arch in ARCHS:
            decisions.clear()
            row = {"arch": arch, "kernel": getattr(src, "name", "?")}
            try:
                real_compile(src, target=GPUTarget("hip", arch, 64), options=options)
                status = "ok"
            except Exception as exc:  # a kernel may simply not be supported on an arch
                status = type(exc).__name__
            if not decisions:
                row.update(status=status if status != "ok" else "no-decision")
                rows.append(row)
                continue
            name, (seen, changed, chosen) = next(iter(decisions.items()))
            default = seen[0][1]
            winner = min(seen, key=lambda ls: (ls[1].cost, ls[0] != "default"))[0]
            row.update(
                kernel=name,
                occupancy=default.occupancy,
                loop_spills=default.loop_spill_ops,
                loop_slots=default.loop_issue_slots,
                default_cost=round(default.cost),
                spilling_dominates=int(default.spilling_dominates),
                winner=winner,
                chosen_cost=round(chosen.cost),
                changed=int(changed),
                status=status,
            )
            rows.append(row)

    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'kernel':<34}{'arch':<9}{'spills':>7}{'slots':>7}{'dom':>5}{'changed':>9}  status")
    for r in rows:
        print(f"{str(r.get('kernel'))[:33]:<34}{r['arch']:<9}{str(r.get('loop_spills','-')):>7}"
              f"{str(r.get('loop_slots','-')):>7}{str(r.get('spilling_dominates','-')):>5}"
              f"{str(r.get('changed','-')):>9}  {r.get('status')}")


if __name__ == "__main__":
    main()
