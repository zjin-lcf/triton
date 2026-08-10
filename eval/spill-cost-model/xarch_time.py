#!/usr/bin/env python3
"""Measure the cost model's compile-time overhead, per arch.

Captures the kernels a driver script compiles, then times codegen for each arch
with the model disabled and enabled. Kernels that do not trigger the search
should show no difference; kernels that do pay for the extra codegen runs.

Usage: xarch_time.py <driver.py> [driver args...]
"""

import os
import runpy
import statistics
import sys
import time

ARCHS = tuple(os.environ.get("XARCH_ARCHS", "gfx950,gfx942").split(","))
REPS = 3
# An autotuned kernel compiles dozens of configs and timing every one of them
# three times per arch takes longer than it is worth; cap it when sampling.
LIMIT = int(os.environ.get("XARCH_TIME_LIMIT", "0"))


def main():
    script = sys.argv[1]
    argv = sys.argv[2:]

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

    sites = [(tcc, "compile"), (triton.compiler, "compile"), (triton, "compile")]
    for mod, attr in sites:
        setattr(mod, attr, capture)
    sys.argv = [script] + argv
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass
    finally:
        for mod, attr in sites:
            setattr(mod, attr, real_compile)

    searched = {}
    original = scm.select_best

    def patched(llvm_ir, kernel_name, compile_asm, default_asm, log=None):
        seen = []
        chosen = original(llvm_ir, kernel_name, compile_asm, default_asm, lambda l, s: seen.append((l, s)))
        searched[kernel_name] = len(seen) - 1
        return chosen

    scm.select_best = patched

    def timed(src, options, arch, enabled):
        os.environ["TRITON_HIP_USE_SPILL_COST_MODEL"] = "1" if enabled else "0"
        best = []
        for _ in range(REPS):
            t = time.perf_counter()
            real_compile(src, target=GPUTarget("hip", arch, 64), options=options)
            best.append(time.perf_counter() - t)
        return min(best)

    print(f"\n{'kernel':<34}{'arch':<9}{'cands':>6}{'off (s)':>10}{'on (s)':>10}{'overhead':>10}")
    for src, options in captured[:LIMIT] if LIMIT else captured:
        options.pop("arch", None)
        for arch in ARCHS:
            off = timed(src, options, arch, False)
            searched.clear()
            on = timed(src, options, arch, True)
            cands = max(searched.values()) if searched else 0
            name = str(getattr(src, "name", "?"))[:33]
            print(f"{name:<34}{arch:<9}{cands:>6}{off:>10.2f}{on:>10.2f}{(on / off - 1):>9.0%}")


if __name__ == "__main__":
    main()
