#!/usr/bin/env python3
"""Search aiter's Triton benchmarks for a kernel that trips the gate on gfx942.

The four benchmarks `gfx942_validate.sh` covers are the ones tied to
ROCm/aiter#4137, and on gfx942 none of them passes the dominance gate, so a
timed A/B there can only ever confirm that the model is inert. This walks the
rest of aiter's benchmark suite looking for a gfx942 kernel that does pass, which
is what a timed A/B needs in order to say anything.

Each benchmark is run under `xarch_check.py`, whose CSV records the gate inputs
per kernel. Benchmarks that cannot run on this device (MXFP4 needs gfx950) fail
fast and are reported as skipped.

Usage: gfx942_sweep.py <aiter-checkout> <outdir> [bench.py ...]
"""

import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TIMEOUT = int(os.environ.get("SWEEP_TIMEOUT", "1200"))

# Ordered so the register-hungry kernels are reached first: a gate hit is the
# point of the sweep and there is no reason to wait for the elementwise ops.
PRIORITY = [
    "bench_mla.py",
    "bench_mla_decode.py",
    "bench_mla_decode_rope.py",
    "bench_batch_prefill.py",
    "bench_deepgemm_attention.py",
    "bench_sparse_attention_dsv4.py",
    "bench_pa_prefill.py",
    "bench_pa_decode.py",
    "bench_hstu_attn.py",
    "bench_fav3_sage.py",
    "bench_sage.py",
    "bench_la.py",
    "bench_la_paged_decode.py",
    "bench_mhc.py",
    "bench_fp8_mqa_logits.py",
    "bench_moe.py",
    "bench_moe_gemm_a8w8_blockscale.py",
    "bench_moe_gemm_a8w8.py",
    "bench_moe_gemm_a8w4.py",
    "bench_moe_gemm_int8_smoothquant.py",
    "bench_gemm_a8w8_blockscale.py",
    "bench_gemm_a8w8_per_token_scale.py",
    "bench_gemm_a8w8.py",
    "bench_gemm_a16w8_blockscale.py",
    "bench_gmm.py",
    "bench_fused_gemm_a8w8_blockscale_a16w16.py",
    "bench_fused_gemm_a8w8_blockscale_mul_add.py",
    "bench_conv2d.py",
]


def bench_list(aiter, extra):
    d = os.path.join(aiter, "op_tests", "op_benchmarks", "triton")
    if extra:
        return [os.path.join(d, os.path.basename(b)) for b in extra]
    every = sorted(f for f in os.listdir(d) if f.startswith("bench_") and f.endswith(".py"))
    ordered = [b for b in PRIORITY if b in every] + [b for b in every if b not in PRIORITY]
    return [os.path.join(d, b) for b in ordered]


def run_one(script, outdir, aiter):
    name = os.path.basename(script)[:-3]
    csv_path = os.path.join(outdir, f"sweep_{name}.csv")
    log_path = os.path.join(outdir, f"sweep_{name}.log")
    env = dict(os.environ, XARCH_ARCHS="gfx942", TRITON_ALWAYS_COMPILE="1",
               TRITON_CACHE_DIR=os.path.join(outdir, "cache", name))
    started = time.time()
    with open(log_path, "w") as log:
        try:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "xarch_check.py"), csv_path, script],
                                 cwd=aiter, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return name, rc, time.time() - started, csv_path


def gate_hits(csv_path):
    if not os.path.exists(csv_path):
        return [], 0
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    scored = [r for r in rows if r.get("loop_spills") not in (None, "")]
    return [r for r in scored if r.get("spilling_dominates") == "1"], len(scored)


def main():
    aiter, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    scripts = bench_list(aiter, sys.argv[3:])
    print(f"sweeping {len(scripts)} benchmarks on gfx942, timeout {TIMEOUT}s each", flush=True)

    all_hits, total = [], 0
    for i, script in enumerate(scripts, 1):
        name, rc, secs, csv_path = run_one(script, outdir, aiter)
        hits, scored = gate_hits(csv_path)
        total += scored
        all_hits += [(name, h) for h in hits]
        status = "ok" if rc == 0 else f"rc={rc}"
        print(f"[{i}/{len(scripts)}] {name:<58} {secs:6.0f}s {status:<10} "
              f"kernels={scored:<4} gate_hits={len(hits)}", flush=True)
        if hits:
            for h in hits:
                print(f"    GATE HIT {h['kernel']} spills={h['loop_spills']} slots={h['loop_slots']} "
                      f"winner={h['winner']} changed={h['changed']}", flush=True)

    print(f"\n=== {len(all_hits)} gate hits over {total} scored gfx942 kernels ===")
    for name, h in all_hits:
        print(f"{name}: {h['kernel']} spills={h['loop_spills']} slots={h['loop_slots']} "
              f"cost={h['default_cost']}->{h['chosen_cost']} winner={h['winner']} changed={h['changed']}")
    print("SWEEP_DONE")


if __name__ == "__main__":
    main()
