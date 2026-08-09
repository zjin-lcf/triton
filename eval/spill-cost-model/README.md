# Validating the AMD spill cost model on gfx942

Scratch tooling for checking what the change in this branch does on gfx942
(MI300/MI300A). It is not part of the proposed upstream change and will be
dropped before the pull request is opened.

Everything below was measured on an MI300A (gfx942, 228 CUs), ROCm 7.x, torch
2.10.0.dev+rocm7.0, against aiter at `868ac1f`. Two Triton builds were used: a
source build of this branch (3.8.0, LLVM `b010a18d`) and the shipping ROCm
Triton 3.7.1 wheel with the same three Python files patched in, since 3.7 is
what aiter's wheels carry.

## What this is checking

Triton pins `amdgpu-waves-per-eu` to `N,N`, so LLVM treats the occupancy target
as a hard register budget. When the scheduler's pressure exceeds it the
allocator spills, and scratch traffic inside a hot loop can cost more than the
occupancy being protected. The change compiles the default configuration as
before, and only if spill traffic outweighs everything else in the hot loop does
it try `iterative-minreg` and keep it if a cost model scores it more than 15%
cheaper.

## Result

**The model does act on gfx942, and where it acts it is right.** Every kernel it
changed got faster, by 33-38%.

The four benchmarks tied to [ROCm/aiter#4137](https://github.com/ROCm/aiter/issues/4137)
are not where that happens. On gfx942 none of their kernels passes the dominance
gate, so the model is inert on them:

| benchmark | gfx942 kernels scored | pass the gate | codegen changed |
|---|---|---|---|
| `bench_mha` | 146 | 0 (max 12 loop spills) | 0 |
| `bench_unified_attention` | 3 | 0 | 0 |
| `bench_extend_attention` | 2 | 0 | 0 |
| `bench_gemm_a8wfp4` | — | — | cannot run on gfx942, MXFP4 is gfx950+ |
| #4137's own shape | 1 | 0 (0 loop spills, 544 slots) | 0 |

At #4137's shape the kernel measures 23.99 ms with the model off and 23.90 ms
with it on under the 3.7.1 wheel, and compiles byte-identically. The gate
declines before any search, so this is guaranteed rather than merely observed.

Sweeping all 57 of aiter's Triton benchmarks (`gfx942_sweep.py`) is where it
fires. Of **483 gfx942 kernels, 27 pass the gate and 26 get different codegen**,
across six benchmarks:

| kernel | benchmark | gfx942 kernels scored | pass the gate | codegen changed |
|---|---|---|---|---|
| `_sparse_attn_prefill_kernel` | `bench_sparse_attention_dsv4` | 80 | 19 | 6 |
| `_batched_gemm_a8w8_kernel` 256x256x64 | `bench_batched_gemm_a8w8` | 12 | 4 | 4 |
| `_batched_gemm_bf16_kernel` 256x256x64 | `bench_batched_gemm_bf16` | 12 | 4 | 4 |
| `_gemm_a16_w16_kernel` 256x256x64 | `bench_ff_a16w16_fused` | 15 | 4 | 4 |
| `_gemm_a16_w16_kernel` 256x256x64 | `bench_gemm_a16w16` | 15 | 4 | 4 |
| `_fused_moe_kernel` 256x256x64 | `bench_moe` | 1 | 1 | 1 |

The GEMM kernels all share a shape: a 256x256x64 tile spilling 9-28 values into
a 160-470 slot loop, which is dense enough for the gate. Unlike the DSV4 kernel
these are not autotuned at run time — aiter picks the config from a tuned table —
so the kernel the model rewrites is the one that ships.

### The DSV4 sparse MLA prefill kernel

This kernel is `@triton.autotune`d over 43 valid configs, so an end-to-end
benchmark number cannot attribute anything: the autotuner's top two configs sit
within 3% of each other and the winner flips between runs, moving the reported
time by up to 15% with the model *disabled*. `gfx942_pin_config.py` pins one
config at a time so the only difference between the two columns is the
scheduling strategy.

Q=8192, topk=1024, 128 heads, head_dim 512, median of 3 trials of 50 reps:

| BLOCK_H / BLOCK_K / nkdim / warps / stages | loop spills | model off | model on | |
|---|---|---|---|---|
| 64 / 32 / 16 / 8 / 1 — the autotuner's pick | 0 | 9.269 ms | 9.267 ms | unchanged |
| 64 / 64 / 16 / 8 / 1 | 201 | 53.284 ms | 35.491 ms | -33% |
| 64 / 16 / 32 / 8 / 1 | 87 | 69.041 ms | 42.814 ms | -38% |
| 32 / 64 / 16 / 8 / 1 | 184 | 94.890 ms | 59.813 ms | -37% |
| the other 39 configs | 0-290 | | | within noise |

Q=4096, topk=512 reproduces it: the same three configs change, by -35%, -37%
and -38%, and the autotuner's pick is again untouched at 2.542 vs 2.541 ms.

Two things follow. The model's ranking holds on gfx942 and not only on the
gfx950 the parameters were fitted against, which is the calibration limitation
the change lists. And because the configs it improves are the slow ones the
autotuner would never select, this kernel's delivered performance does not move
either — the win is real but latent, reachable only if the autotuner's pruning
were to admit those configs.

Note the 39 unchanged configs include some that spill heavily and pass the gate
without a candidate beating `MIN_GAIN`; those cost an extra codegen run and
nothing else.

### The GEMM kernels are still unresolved

No regression was found on them, but no clean win was confirmed either, because
aiter's GEMM benchmarks cannot resolve an effect this size. With the default
`do_bench` the shapes of interest disagree with themselves by 20-60% between
repetitions; `--cudagraph` fixes most of that but small-M shapes still swing 40-90%.
One shape, `bench_gemm_a16w16` at M=1024 N=1280 K=8192, moved +22.5% with a 4.8%
spread, which would be the second on-device win if it holds.

It is reported here as unresolved rather than as a result. Attributing a row of
those sweeps to a kernel is unsound: every shape runs in one process, Triton
compiles one specialization per signature and later shapes reuse whichever one an
earlier shape compiled, so which shape a rewritten kernel actually serves depends
on sweep order. `gfx942_gemm_ab.py` calls the op directly at a fixed shape and is
stable to 0.1%, but at the shapes tried it compiles a specialization the model
never touches, so it does not settle the question either. Settling it needs the
two compiled variants of one kernel timed against each other in a single process.

## Expected result, and what would falsify it

A kernel whose codegen the model changes should get faster or stay level. One
that gets slower is the interesting outcome: it would mean the ranking that was
fitted on gfx950 does not transfer, and the model should then be scoped to the
targets it was calibrated on.

Do not read an end-to-end regression on an autotuned kernel as that
counter-example without pinning configs first. `bench_sparse_attention_dsv4`
reports the model 14% slower on some runs and level on others, purely from which
config the autotuner lands on; pinning shows every config it touched got faster.

## Setup

Build Triton from this branch. `MAX_JOBS` matters: an unconstrained parallel
build ran out of memory on a 96-core node.

```bash
git clone https://github.com/zjin-lcf/triton.git
cd triton && git checkout amd-spill-aware-sched-selection
pip install -r python/requirements.txt
MAX_JOBS=20 pip install -e .
```

The benchmarks live in aiter's `op_tests`, which must come from the **same
version as the installed aiter** — `op_tests` from a newer commit imports
modules that an older installed aiter does not have. Check what is installed and
match it:

```bash
python -c "import aiter, os; print(os.path.dirname(aiter.__file__))"
git clone https://github.com/ROCm/aiter.git aiter-src
cd aiter-src && git checkout v0.1.16.post2   # the tag matching the installed aiter
```

`matplotlib`, `pandas` and `pytest` are needed by aiter's benchmark harness
rather than by Triton.

## Running

```bash
cd triton/eval/spill-cost-model
./gfx942_validate.sh /path/to/aiter-src ./gfx942_results
```

Each benchmark runs with the model disabled and enabled, twice, in reversed
order so thermal drift shows up as disagreement between repetitions rather than
as a fake win. Every run gets its own Triton cache so no compile is reused
across configurations. Expect roughly 30-60 minutes depending on the node.

Then pin configs for any kernel the decisions section reports as changed:

```bash
for cm in 0 1; do
  TRITON_HIP_USE_SPILL_COST_MODEL=$cm TRITON_CACHE_DIR=/tmp/pin_$cm \
    python gfx942_pin_config.py --num-q 8192 --topk 1024
done
```

## Reading the output

Three sections per run:

1. **decisions** — per kernel, the hot loop's spill count and issue slots,
   whether spilling dominated, and whether codegen actually changed. Needs no
   GPU, so it is the cheapest signal that anything differs.
2. **timed A/B** — the benchmark tables.
3. **comparison** — per shape, the mean of both repetitions with the model off
   and on, the change, and the spread within a configuration. A shape is flagged
   only when it moves by more than three times that spread, so noise is not
   reported as a result.

The last line is a verdict per benchmark. Treat a flagged autotuned kernel as a
question, not an answer, and follow it with `gfx942_pin_config.py`.

## Individual tools

Each runs standalone if the full sweep is more than needed:

```bash
# Per-kernel decisions for any script. XARCH_ARCHS defaults to both arches.
TRITON_ALWAYS_COMPILE=1 python xarch_check.py out.csv <script.py> [args...]

# Compile-time overhead of the search, per arch.
TRITON_ALWAYS_COMPILE=1 python xarch_time.py <script.py> [args...]

# Hunt for a kernel that passes the gate across all of aiter's benchmarks.
python gfx942_sweep.py /path/to/aiter-src ./sweep_out

# One config at a time, so the autotuner cannot confound the comparison.
python gfx942_pin_config.py --num-q 8192 --topk 1024

# One GEMM shape per process, which aiter's own GEMM benchmark is too noisy for.
python gfx942_gemm_ab.py

# Just the #4137 shape.
TRITON_HIP_USE_SPILL_COST_MODEL=1 python repro_aiter_unified_attention_perf.py \
    --ua-debug-json ua_debug_qwen3_5_397b_prefill.json
```

`TRITON_ALWAYS_COMPILE=1` is needed for these so the on-disk cache does not hand
back a kernel compiled under the other configuration.

### Why the cross-arch numbers cannot be trusted

`xarch_check.py` recompiles a captured kernel for another arch, which is cheap
and needs no device, but `JITFunction` hands `compile()` the *fully populated*
`HIPOptions` of the arch it is running on. Replaying that dict against another
target pinned the source arch's fp8 and dot-precision settings onto it, so the
"other arch" rows described code neither arch would ever emit. The fields
`HIPBackend.parse_options` derives from the target are now dropped before the
replay.

That is not enough to make this kernel's cross-arch rows meaningful, though: at
#4137's shape aiter feeds gfx942 the `fp8e4b8` UZ variant, which gfx950 does not
support and Triton upcasts to fp16 with a warning. The dtype is chosen above
Triton, so no amount of option fixing recovers it.

Concretely, this is where the earlier claim that gfx942 spills 96 values in a
16469-slot loop came from — a gfx950 option set compiled for gfx942 on a gfx950
box. Natively, gfx942 spills nothing there and its hot loop is 544 slots. Only
same-arch rows mean anything; use another machine, not another target.

## Knobs

| variable | default | meaning |
|---|---|---|
| `TRITON_HIP_USE_SPILL_COST_MODEL` | 1 | enable the model; 0 restores current behaviour exactly |
| `TRITON_HIP_DUMP_SPILL_COST_MODEL` | 0 | print the cost of the default and each candidate |
| `XARCH_ARCHS` | `gfx950,gfx942` | which targets the replay tools compile for |
| `XARCH_TIME_LIMIT` | 0 | cap how many captured kernels `xarch_time.py` times |
| `SWEEP_TIMEOUT` | 1200 | per-benchmark timeout in `gfx942_sweep.py` |

## Compile-time cost

A kernel that passes the gate pays one extra codegen run; Triton caches compiled
kernels on disk, so this is paid once per kernel rather than per run. Measured
natively on gfx942 with three repetitions, taking the minimum:

| case | overhead |
|---|---|
| does not pass the gate (19 of 24 sampled DSV4 configs, and #4137's kernel) | -3% to +3%, i.e. the assembly scan is free |
| passes the gate and searches (5 of 24 sampled DSV4 configs) | +21% to +32% |
