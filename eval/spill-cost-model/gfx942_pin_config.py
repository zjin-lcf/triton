#!/usr/bin/env python3
"""Time one autotune config at a time for aiter's DSV4 sparse MLA prefill kernel.

This kernel is the one gfx942 case found where the cost model passes the
dominance gate and changes codegen, so it is the only place a gfx942 timing can
say whether the model's ranking is right. It is autotuned, though, and its two
best configs are close enough that the winner flips between runs, which buries
the codegen difference under the autotuner's own noise.

Pinning the autotuner to a single config removes that: each row below compares
the same config compiled with the model disabled and enabled, so any difference
is the scheduling strategy and nothing else.

Usage: gfx942_pin_config.py [--num-q 8192] [--topk 1024] [--reps 100]

Run it once with TRITON_HIP_USE_SPILL_COST_MODEL=0 and once with 1; each run
prints the per-config time along with what the model saw, so the two outputs can
be joined on the config.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys

import torch
import triton

BENCH_DIR = os.path.join(os.environ.get("AITER_SRC", "/tmp/aiter_inv"), "op_tests", "op_benchmarks", "triton")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-q", type=int, default=8192)
    p.add_argument("--topk", type=int, default=1024)
    p.add_argument("--num-heads", type=int, default=128)
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--trials", type=int, default=3, help="repeat the timing loop and report the median")
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, BENCH_DIR)
    import bench_sparse_attention_dsv4 as bench

    from aiter.ops.triton._triton_kernels.attention import sparse_attention_dsv4 as mod
    from triton.backends.amd import spill_cost_model as scm

    enabled = os.environ.get("TRITON_HIP_USE_SPILL_COST_MODEL", "1") != "0"
    autotuner = mod._sparse_attn_prefill_kernel
    all_configs = list(autotuner.configs)

    device = "cuda"
    head_dim = bench.HEAD_DIM
    torch.manual_seed(0)
    q = torch.randn(args.num_q, args.num_heads, head_dim, device=device, dtype=torch.bfloat16)
    kv = torch.randn(args.num_q, head_dim, device=device, dtype=torch.bfloat16)
    indices, indptr, _ = bench._build_csr(args.num_q, args.num_q, args.topk, device)
    attn_sink = torch.empty(1, device=device, dtype=torch.float32)
    out = torch.empty_like(q)
    scale = head_dim**-0.5

    # What the model saw for the config currently being compiled.
    seen = []
    original = scm.select_best

    def watched(llvm_ir, kernel_name, compile_asm, default_asm, log=None):
        trace = []
        chosen = original(llvm_ir, kernel_name, compile_asm, default_asm, lambda l, s: trace.append((l, s)))
        if trace:
            seen.append((trace, chosen is not default_asm))
        return chosen

    scm.select_best = watched

    print(f"gfx942 pinned-config timing, model {'ON' if enabled else 'OFF'}: "
          f"num_q={args.num_q} topk={args.topk} heads={args.num_heads} head_dim={head_dim}")
    print(f"{'BLOCK_H':>8}{'BLOCK_K':>8}{'nkdim':>7}{'warps':>6}{'stages':>7}"
          f"{'spills':>8}{'slots':>7}{'dom':>5}{'changed':>8}{'ms':>10}")

    rows = []
    for cfg in all_configs:
        autotuner.configs = [cfg]
        autotuner.cache.clear()
        seen.clear()

        def run():
            bench._launch_prefill("triton", q, kv, indices, indptr, out, args.num_q, args.num_heads, head_dim, False,
                                  attn_sink, scale)

        try:
            run()
            torch.cuda.synchronize()
        except Exception as exc:  # a config can be invalid for this shape
            print(f"{cfg.kwargs['BLOCK_H']:>8}{cfg.kwargs['BLOCK_K']:>8}{cfg.kwargs['matrix_instr_nonkdim']:>7}"
                  f"{cfg.num_warps:>6}{cfg.num_stages:>7}  skipped: {type(exc).__name__}")
            continue

        times = [bench._bench(run, warmup=args.warmup, reps=args.reps) for _ in range(args.trials)]
        ms = statistics.median(times)

        spills = slots = dom = changed = "-"
        if seen:
            trace, did_change = seen[0]
            default = trace[0][1]
            spills, slots = default.loop_spill_ops, default.loop_issue_slots
            dom, changed = int(default.spilling_dominates), int(did_change)

        print(f"{cfg.kwargs['BLOCK_H']:>8}{cfg.kwargs['BLOCK_K']:>8}{cfg.kwargs['matrix_instr_nonkdim']:>7}"
              f"{cfg.num_warps:>6}{cfg.num_stages:>7}{str(spills):>8}{str(slots):>7}{str(dom):>5}"
              f"{str(changed):>8}{ms:>10.3f}", flush=True)
        rows.append((cfg, ms))

    if rows:
        best_cfg, best_ms = min(rows, key=lambda r: r[1])
        print(f"\nfastest config: BLOCK_H={best_cfg.kwargs['BLOCK_H']} BLOCK_K={best_cfg.kwargs['BLOCK_K']} "
              f"nkdim={best_cfg.kwargs['matrix_instr_nonkdim']} warps={best_cfg.num_warps} "
              f"stages={best_cfg.num_stages} at {best_ms:.3f} ms")
    print("PIN_DONE")


if __name__ == "__main__":
    main()
