# Validating the AMD spill cost model on gfx942

Scratch tooling for checking what the change in this branch does on gfx942
(MI300/MI300A). It is not part of the proposed upstream change and will be
dropped before the pull request is opened.

Everything below was measured on an MI300A (gfx942, 228 CUs), ROCm 7.x, torch
2.10.0.dev+rocm7.0, against aiter at `868ac1f`, using a source build of this
branch (Triton 3.8.0, LLVM `b010a18d`). Numbers from the shipping ROCm Triton
3.7.1 wheel are reported separately where they differ, because **which kernels
spill is a property of the LLVM version** and the two do not agree.

## What this is checking

Triton pins `amdgpu-waves-per-eu` to `N,N`, so LLVM treats the occupancy target
as a hard register budget. When the scheduler's pressure exceeds it the
allocator spills, and scratch traffic inside a hot loop can cost more than the
occupancy being protected. The change compiles the default configuration as
before, and only if spill traffic outweighs everything else in the hot loop does
it try `iterative-minreg` and keep it if a cost model scores it more than 15%
cheaper.

## Result

**Across all 57 of aiter's Triton benchmarks, the model rewrites kernels in 6 of
them, and every rewritten kernel it was possible to launch got faster. 34
kernels timed, zero regressions, median -66%.**

Each row below is one compiled kernel timed against the other compiled variant
of *itself*, launched with the arguments it was really called with, alternating
in a single process (`gfx942_variant_ab.py`). `n` is how many distinct compiled
kernels of that family were measured.

| benchmark | kernel | config source | n | loop spills | loop slots | model off | model on | median | range |
|---|---|---|---|---|---|---|---|---|---|
| `bench_gemm_a16w8_blockscale` | `_gemm_a16w8_blockscale_kernel` | tuned table | 12 | 36-56 | 723-792 | 0.774 ms | 0.248 ms | **-67.0%** | -77.7 to -48.0% |
| `bench_gemm_a8w8_blockscale` | `_gemm_a8w8_blockscale_kernel` | tuned table | 11 | 18-30 | 478-512 | 0.458 ms | 0.142 ms | **-68.7%** | -77.0 to -63.5% |
| `bench_mla` | `_mla_decode_fwd_kernel` | tuned table | 1 | 64 | 1530 | 0.288 ms | 0.157 ms | **-45.6%** | — |
| `bench_sparse_attention_dsv4` | `_sparse_attn_prefill_kernel` | `@triton.autotune` | 6 | 87-201 | 882-2151 | 0.848 ms | 0.545 ms | **-35.7%** | -37.9 to -30.2% |
| `bench_pa_prefill` | `_fwd_kernel` | tuned table | 2 | 26 | 1096 | 11.049 ms | 8.095 ms | **-26.8%** | -26.8 to -26.7% |
| `bench_la` | `la_persistent` | tuned table | 2 | 43 | 965 | 0.285 ms | 0.220 ms | **-22.9%** | -23.2 to -22.6% |

Times are medians of 4 alternated trials of 200 reps. 22 of the 34 kernels
agree to within 5% between trials; the noisiest is 18%, and no kernel's spread
comes close to explaining its change. `bench_mla` was measured twice from
independent runs and reported -46.5% and -45.6%.

The remaining 51 benchmarks have no kernel the model rewrites, so their code is
byte-identical with the model enabled and disabled.

### Whether a win is delivered or latent

Only one of the six is autotuned at run time, and that distinction decides
whether a win reaches an application:

- **`bench_sparse_attention_dsv4` is latent.** The kernel is `@triton.autotune`d
  over 43 configs. The configs the model improves are ones the autotuner rejects
  anyway, and the config it selects does not spill, so the gate declines on it and
  end-to-end time does not move. Pinning configs (`gfx942_pin_config.py`) shows
  the autotuner's pick at 9.269 ms with the model off and 9.267 ms with it on.
- **The other five are delivered.** They are plain `@triton.jit` with the config
  chosen in Python from aiter's tuned tables (`_get_config(M, N, K)`), so the
  kernel the model rewrites is the kernel that ships. The two blockscale GEMM
  families are ordinary FP8 and INT8 quantized GEMMs.

This is also the answer to "why not leave it to the autotuner". An autotuner can
only rank what the compiler gives it: a config that spills looks slow and gets
discarded, and nothing reveals that the same config compiled with
`iterative-minreg` would have been the fastest. Where a library ships a tuned
table instead, as five of these six do, there is no autotuner in the loop at all.
And a table is fitted against one compiler — the bug that motivated this change
is a compiler change with the config held constant, which no table can react to.

### Both gates do work

| benchmark | kernels compiled | pass the dominance gate | codegen changed |
|---|---|---|---|
| `bench_gemm_a16w8_blockscale` | 12 | 12 | 12 |
| `bench_gemm_a8w8_blockscale` | 12 | 11 | 11 |
| `bench_sparse_attention_dsv4` | 80 | 19 | 6 |
| `bench_pa_prefill` | 3 | 2 | 2 |
| `bench_mla` | 2 | 1 | 1 |
| `bench_batched_gemm_a8w8` | 11 | 4 | **0** |
| `bench_batched_gemm_bf16` | 6 | 0 | 0 |
| `bench_moe` | 1 | 0 | 0 |

`MIN_GAIN` declines far more often than it accepts: 13 of DSV4's 19 gate-passing
kernels and all 4 of `batched_gemm_a8w8`'s keep the default assembly.

`bench_batched_gemm_a8w8` is the clearest case for the second gate: four kernels
spill 58 values into a 451-slot loop, which clears dominance comfortably (1740
against 319), and then no candidate clears `MIN_GAIN`, so the assembly is
returned unchanged. The gate declines rather than churning codegen on a
prediction inside the model's own error.

## Why the measurement is done at the kernel level

An end-to-end op timing cannot attribute a change to this model, because four
things move at once:

1. **The codegen change** — the only one of interest.
2. **Which config an autotuner landed on.** On DSV4 the top two configs sit
   within 3% and the winner flips between runs, moving reported time up to 15%
   with the model *disabled*. One such run reads as the model being 14% slower.
3. **Cache reuse.** `TRITON_HIP_USE_SPILL_COST_MODEL` was missing from
   `CACHE_INVALIDATING_ENV_VARS`, so with a warm shared cache a run with the knob
   off could be handed kernels compiled with it on. Fixed in this branch; verified
   by the same kernel now hashing differently under the two settings.
4. **Specialization reuse.** Every shape in a benchmark runs in one process and
   Triton compiles one specialization per signature, so later shapes reuse
   whichever kernel an earlier shape compiled. Which shape a rewritten kernel
   serves depends on sweep order, which makes a row unattributable in principle.

`gfx942_variant_ab.py` removes all four by construction: it captures the source,
options and real launch arguments of each rewritten kernel, compiles that kernel
both ways, and launches both with those arguments in one process. Only the
scheduling strategy differs.

For reference, aiter's own GEMM benchmarks disagree with themselves by 20-60%
between repetitions on the shapes of interest, and `--cudagraph` still leaves
40-90% on small-M shapes — an order of magnitude more than the effects being
measured.

### The replay sweep is for discovery only

`gfx942_sweep.py` finds candidates by replaying captured kernels through a fresh
compile (`xarch_check.py`). That reconstruction is not always the compile the
benchmark performs: on `bench_batched_gemm_a8w8` the replay sees 46 spills in a
594-slot loop and reports four kernels rewritten, where the live compile sees 58
in 451 and rewrites none. Use the sweep to find candidates and the live tools
(`gfx942_live_decisions.py`, `gfx942_variant_ab.py`) for any claim.

### The affected kernels differ by LLVM version

The same aiter commit on the same device, under the two Triton builds:

| kernel | 3.7.1 wheel | 3.8.0 source build |
|---|---|---|
| `_gemm_a16_w16_kernel` 256x256x64 | 9 spills in a 202-slot loop, rewritten | no spills, untouched |
| `_mla_decode_fwd_kernel` | no gate hit | 64 spills in 1530 slots, rewritten |

This is the same version sensitivity the change is motivated by, seen from the
inside: on gfx950 the aiter `unified_attention` kernel spills 87 values under the
LLVM the 3.7 wheels carry where it spilled 5 under 3.6. It is an argument for
deciding at compile time from the generated assembly rather than from a table,
and a reason not to read a kernel list from one build as fixed.

## Expected result, and what would falsify it

A kernel whose codegen the model changes should get faster or stay level. One
that gets slower is the interesting outcome: it would mean the ranking fitted on
gfx950 does not transfer, and the model should then be scoped to the targets it
was calibrated on. Over 34 kernels on gfx942, none did.

Do not read an end-to-end regression on an autotuned kernel as that
counter-example. `bench_sparse_attention_dsv4` reports the model 14% slower on
some runs and level on others, purely from which config the autotuner lands on.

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

`matplotlib` and `pandas` are needed by aiter's benchmark harness rather than by
Triton.

## Running

The whole suite, sharded across the GPUs on the node. Each shard runs its
benchmarks, finds the kernels the model rewrites on the live compile path, and
times both variants of each:

```bash
cd triton/eval/spill-cost-model
for s in 0 1 2 3; do
  AB_GPU=$s python gfx942_ab_sweep.py /path/to/aiter-src ./ab_out $s 4 &
done
```

Expect 30-60 minutes per shard. `bench_la` hangs on some nodes and is killed at
`AB_TIMEOUT`. Then aggregate `ab_out/ab_*.txt`; a row with a negative change and
a spread well under it is a win on that kernel.

## Individual tools

```bash
# Both variants of every rewritten kernel in one benchmark, timed.
python gfx942_variant_ab.py /path/to/bench_gemm_a8w8_blockscale.py

# What the model decided for every kernel a benchmark actually compiles.
python gfx942_live_decisions.py /path/to/bench_batched_gemm_a8w8.py

# Candidate discovery across the suite. Replay-based: confirm hits with the tools above.
python gfx942_sweep.py /path/to/aiter-src ./sweep_out

# Per-kernel decisions for any script, and for other targets. Replay-based.
TRITON_ALWAYS_COMPILE=1 python xarch_check.py out.csv <script.py> [args...]

# Compile-time overhead of the search, per arch.
TRITON_ALWAYS_COMPILE=1 python xarch_time.py <script.py> [args...]

# One autotuner config at a time, for an autotuned kernel.
python gfx942_pin_config.py --num-q 8192 --topk 1024

# End-to-end A/B over the four benchmarks tied to ROCm/aiter#4137, each
# configuration run twice in reversed order with its own cache, compared by
# compare_gfx942.py. Read it as a sanity check, not as attribution: see above.
./gfx942_validate.sh /path/to/aiter-src ./gfx942_results

# Just the #4137 shape.
TRITON_HIP_USE_SPILL_COST_MODEL=1 python repro_aiter_unified_attention_perf.py \
    --ua-debug-json ua_debug_qwen3_5_397b_prefill.json
```

`TRITON_ALWAYS_COMPILE=1` is needed for the replay tools so the on-disk cache
does not hand back a kernel compiled under the other configuration.

### Why the cross-arch numbers cannot be trusted

`xarch_check.py` recompiles a captured kernel for another arch, which is cheap
and needs no device, but `JITFunction` hands `compile()` the *fully populated*
`HIPOptions` of the arch it is running on. Replaying that dict against another
target pinned the source arch's fp8 and dot-precision settings onto it, so the
"other arch" rows described code neither arch would ever emit. The fields
`HIPBackend.parse_options` derives from the target are now dropped before the
replay.

That is not enough to make cross-arch rows meaningful, though: at #4137's shape
aiter feeds gfx942 the `fp8e4b8` UZ variant, which gfx950 does not support and
Triton upcasts to fp16 with a warning. The dtype is chosen above Triton, so no
amount of option fixing recovers it.

Concretely, this is where the earlier claim that gfx942 spills 96 values in a
16469-slot loop came from — a gfx950 option set compiled for gfx942 on a gfx950
box. Natively, gfx942 spills nothing there and its hot loop is 544 slots. Only
same-arch rows mean anything; use another machine, not another target.

## Knobs

| variable | default | meaning |
|---|---|---|
| `TRITON_HIP_USE_SPILL_COST_MODEL` | 1 | enable the model; 0 restores current behaviour exactly |
| `TRITON_HIP_DUMP_SPILL_COST_MODEL` | 0 | print the cost of the default and each candidate |
| `AB_GPU` / `AB_TRIALS` / `AB_REPS` / `AB_WARMUP` | 0 / 4 / 200 / 50 | timing setup for the A/B tools |
| `AB_TIMEOUT` | 1500 | per-benchmark timeout in `gfx942_ab_sweep.py` |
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

The cost lands worst on a run-time autotuned kernel, which pays it per searching
config for a benefit that may be latent, as DSV4 shows. Triton's compiler has no
way to know it is being called from inside an autotuner.
