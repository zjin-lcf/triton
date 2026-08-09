#!/usr/bin/env python3
"""Time aiter's a16w16 GEMM on the shapes whose kernel the cost model changes.

aiter's own `bench_gemm_a16w16.py` disagrees with itself by 20-60% between
repetitions on exactly the shapes of interest, which is more than the effect
being looked for. Its `do_bench` call is short and shares the process with shape
setup for every other shape in the sweep.

This calls the op directly, one shape per process, with a long warmup and a fixed
rep count, and reports the median of several trials. Run it once with
TRITON_HIP_USE_SPILL_COST_MODEL=0 and once with 1 and join on the shape.

Usage: gfx942_gemm_ab.py [--reps 200] [--trials 5]
"""

from __future__ import annotations

import argparse
import os
import statistics

import torch

# N=1280, K=8192 is aiter's own sweep; the square shapes are the ones where the
# 256x256x64 kernel that the model rewrites is selected.
SHAPES = [
    (1024, 1280, 8192),
    (2048, 1280, 8192),
    (4096, 1280, 8192),
    (8192, 1280, 8192),
    (16384, 1280, 8192),
    (4096, 4096, 4096),
    (4096, 4096, 4160),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--bias", action="store_true", default=True)
    p.add_argument("--no-bias", dest="bias", action="store_false")
    return p.parse_args()


def main():
    args = parse_args()
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w16 import generate_gemm_a16w16_inputs
    from triton.backends.amd import spill_cost_model as scm

    enabled = os.environ.get("TRITON_HIP_USE_SPILL_COST_MODEL", "1") != "0"
    dtype = getattr(torch, args.dtype)

    seen = []
    original = scm.select_best

    def watched(llvm_ir, kernel_name, compile_asm, default_asm, log=None):
        trace = []
        chosen = original(llvm_ir, kernel_name, compile_asm, default_asm, lambda l, s: trace.append((l, s)))
        if trace:
            seen.append((trace[0][1], chosen is not default_asm))
        return chosen

    scm.select_best = watched

    print(f"gfx942 a16w16 GEMM, model {'ON' if enabled else 'OFF'}, "
          f"{args.trials} trials of {args.reps} reps, dtype={args.dtype}")
    print(f"{'M':>7}{'N':>7}{'K':>7}{'spills':>8}{'dom':>5}{'changed':>8}{'ms':>10}{'spread':>9}{'TFLOPS':>10}")

    for M, N, K in SHAPES:
        # Built the way aiter's own benchmark builds them: which kernel gets
        # selected depends on the bias and on an output tensor being passed, so
        # a simpler call compiles a specialization the model never touches.
        x, w, bias, out_dtype, y = generate_gemm_a16w16_inputs(M, N, K, dtype, layout="TN", output=True, bias=True)
        seen.clear()

        def run():
            gemm_a16w16(x, w, bias, dtype, y)

        run()
        torch.cuda.synchronize()

        times = []
        for _ in range(args.trials):
            for _ in range(args.warmup):
                run()
            torch.cuda.synchronize()
            ev0, ev1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            ev0.record()
            for _ in range(args.reps):
                run()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1) / args.reps)

        ms = statistics.median(times)
        spread = (max(times) - min(times)) / ms
        tflops = 2 * M * N * K / (ms * 1e-3) / 1e12

        spills = dom = changed = "-"
        if seen:
            default, did_change = seen[0]
            spills, dom, changed = default.loop_spill_ops, int(default.spilling_dominates), int(did_change)

        print(f"{M:>7}{N:>7}{K:>7}{str(spills):>8}{str(dom):>5}{str(changed):>8}"
              f"{ms:>10.3f}{spread:>8.1%}{tflops:>10.1f}", flush=True)

    print("GEMM_AB_DONE")


if __name__ == "__main__":
    main()
