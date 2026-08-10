#!/usr/bin/env python3
"""Time both compiled variants of every kernel the model rewrites, in one process.

Op-level benchmarks could not answer whether the rewritten gfx942 kernels get
faster. aiter's GEMM harnesses disagree with themselves by tens of percent
between repetitions, and a row of those sweeps cannot be attributed to a kernel:
all shapes share one process, Triton compiles one specialization per signature,
and later shapes reuse whichever one an earlier shape compiled.

This works one level down. It runs the benchmark once to capture, for each kernel
the model rewrote, the source and options it was compiled from and the arguments
it was actually launched with. Then it compiles that kernel both ways and
launches both with those captured arguments, alternating, so the two variants are
compared under the same thermal and allocator state with the scheduling strategy
as the only difference.

Usage: gfx942_variant_ab.py <bench.py> [bench args...]
Environment: AB_TRIALS (default 4), AB_REPS (default 200), AB_WARMUP (default 50)
"""

from __future__ import annotations

import os
import runpy
import statistics
import sys

TRIALS = int(os.environ.get("AB_TRIALS", "4"))
REPS = int(os.environ.get("AB_REPS", "200"))
WARMUP = int(os.environ.get("AB_WARMUP", "50"))


def main():
    script = sys.argv[1]
    argv = sys.argv[2:]

    import torch
    import triton
    import triton.compiler
    import triton.compiler.compiler as tcc
    from triton import knobs
    from triton.compiler.compiler import CompiledKernel
    from triton.backends.amd import spill_cost_model as scm

    # Keyed by compiled-kernel hash, not name: an autotuned kernel compiles one
    # variant per config under a single name, and keying by name would collapse
    # them into whichever config compiled first.
    recipes: dict[str, tuple] = {}
    analyses: dict[str, tuple] = {}
    launches: dict[str, list] = {}
    rewritten: list[str] = []

    original = scm.select_best
    pending = {}

    def watched(llvm_ir, kernel_name, compile_asm, default_asm, log=None):
        trace = []
        chosen = original(llvm_ir, kernel_name, compile_asm, default_asm, lambda l, s: trace.append((l, s)))
        if trace:
            default = trace[0][1]
            best = min((s for _, s in trace[1:]), key=lambda s: s.cost, default=default)
            pending[kernel_name] = (default, best, chosen is not default_asm)
        return chosen

    scm.select_best = watched

    real_compile = tcc.compile

    def capture(src, target=None, options=None, **kw):
        pending.clear()
        kernel = real_compile(src, target=target, options=options, **kw)
        key = getattr(kernel, "hash", None)
        for _, (default, best, changed) in pending.items():
            if not changed or key is None or key in recipes:
                continue
            recipes[key] = (src, dict(options or {}), target, getattr(kernel, "name", "?"))
            analyses[key] = (default, best)
            rewritten.append(key)
        return kernel

    sites = [(tcc, "compile"), (triton.compiler, "compile"), (triton, "compile")]
    for mod, attr in sites:
        setattr(mod, attr, capture)

    # `run` is a property on the class, so the recorder has to go on the class to
    # see a launch. Only the first launch of a rewritten kernel is kept, and
    # keeping its arguments keeps the tensors it ran on alive.
    real_run = CompiledKernel.run

    def recording_run(self):
        inner = real_run.__get__(self)
        key = self.hash
        if key in recipes and key not in launches:

            def wrapper(*args):
                launches[key] = list(args)
                return inner(*args)

            return wrapper
        return inner

    CompiledKernel.run = property(recording_run)

    sys.argv = [script] + argv
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass
    finally:
        for mod, attr in sites:
            setattr(mod, attr, real_compile)
        CompiledKernel.run = real_run
        scm.select_best = original

    print(f"\n{len(rewritten)} rewritten kernel(s), {len(launches)} of them launched")
    if not launches:
        print("VARIANT_AB_DONE")
        return

    def build(key, enabled):
        src, options, target, _ = recipes[key]
        knobs.amd.use_spill_cost_model = enabled
        kernel = real_compile(src, target=target, options=options)
        kernel.run  # noqa: B018 - loads the module and populates .function
        return kernel

    def time_ms(kernel, args):
        # Same launch as Triton's, with this variant's own handles and no hooks.
        tail = args[9:]
        call = (args[0], args[1], args[2], args[3], kernel.function, kernel.packed_metadata, None, None, None, *tail)
        for _ in range(WARMUP):
            kernel.run(*call)
        torch.cuda.synchronize()
        ev0, ev1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        ev0.record()
        for _ in range(REPS):
            kernel.run(*call)
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / REPS

    print(f"\n{'kernel':<44}{'spills':>7}{'slots':>7}{'cost':>13}{'off (ms)':>10}{'on (ms)':>10}{'change':>8}{'spread':>8}")
    for key in rewritten:
        if key not in launches:
            continue
        args = launches[key]
        name = recipes[key][3]
        variants = {"off": build(key, False), "on": build(key, True)}
        if variants["off"].hash == variants["on"].hash:
            print(f"{name[:43]:<44}  both variants compiled to the same artifact; skipped")
            continue
        samples = {"off": [], "on": []}
        for _ in range(TRIALS):
            for mode in ("off", "on"):
                samples[mode].append(time_ms(variants[mode], args))
        off, on = statistics.median(samples["off"]), statistics.median(samples["on"])
        default, best = analyses[key]
        spread = max((max(v) - min(v)) / statistics.median(v) for v in samples.values())
        print(f"{name[:43]:<44}{default.loop_spill_ops:>7}{default.loop_issue_slots:>7}"
              f"{f'{default.cost:.0f}->{best.cost:.0f}':>13}{off:>10.4f}{on:>10.4f}{on / off - 1:>7.1%}{spread:>8.1%}")

    print("VARIANT_AB_DONE")


if __name__ == "__main__":
    main()
