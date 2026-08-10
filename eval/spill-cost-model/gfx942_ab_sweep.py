#!/usr/bin/env python3
"""Run the variant A/B over aiter's whole benchmark suite, one shard per GPU.

`gfx942_sweep.py` finds candidates by replaying captured kernels, which can reach
a different verdict than the compile the benchmark actually performs: on
bench_batched_gemm_a8w8 the replay reported four rewritten kernels where the live
path rewrites none, because the model declines the candidate on the live IR. So
discovery has to happen on the live path too, which is what gfx942_variant_ab.py
does, and this just drives it across every benchmark and times whatever it finds.

Usage: gfx942_ab_sweep.py <aiter-src> <out-dir> <shard> <shards>
Environment:
  AB_GPU        device for this shard
  AB_TIMEOUT    per-benchmark seconds (default 1500)
  AB_TRIALS/AB_REPS/AB_WARMUP  passed through to gfx942_variant_ab.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.environ.get("AB_GPU", "0")
TIMEOUT = int(os.environ.get("AB_TIMEOUT", "1500"))


def main():
    aiter_src, out_dir, shard, shards = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(out_dir, exist_ok=True)
    bench_dir = os.path.join(aiter_src, "op_tests", "op_benchmarks", "triton")
    every = sorted(f for f in os.listdir(bench_dir) if f.startswith("bench_") and f.endswith(".py"))
    mine = [b for i, b in enumerate(every) if i % shards == shard]
    print(f"shard {shard}/{shards} on GPU {GPU}: {len(mine)} of {len(every)} benchmarks", flush=True)

    for i, bench in enumerate(mine, 1):
        name = bench[:-3]
        out_file = os.path.join(out_dir, f"ab_{name}.txt")
        cache = f"/tmp/cache_abs_{name}"
        env = dict(os.environ, HIP_VISIBLE_DEVICES=GPU, CUDA_VISIBLE_DEVICES=GPU, TRITON_CACHE_DIR=cache,
                   GPU_ARCHS="gfx942")
        started = time.time()
        try:
            with open(out_file, "w") as fh:
                rc = subprocess.call([sys.executable, os.path.join(HERE, "gfx942_variant_ab.py"),
                                      os.path.join(bench_dir, bench)], stdout=fh, stderr=subprocess.STDOUT,
                                     cwd=aiter_src, env=env, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            rc = "timeout"
        subprocess.run(["rm", "-rf", cache], check=False)

        body = open(out_file).read() if os.path.exists(out_file) else ""
        summary = [ln for ln in body.splitlines() if "rewritten kernel(s)" in ln]
        timed = [ln for ln in body.splitlines() if "->" in ln and "%" in ln]
        status = "ok" if rc == 0 else f"rc={rc}"
        print(f"[{i}/{len(mine)}] {name:<56}{time.time() - started:6.0f}s {status:<10}"
              f"{summary[-1] if summary else 'no decisions'}", flush=True)
        for ln in timed:
            print(f"      {ln}", flush=True)

    print(f"SHARD_{shard}_DONE", flush=True)


if __name__ == "__main__":
    main()
