# Validating the AMD spill cost model on gfx942

Scratch tooling for checking that the change in this branch does not affect
gfx942 (MI300/MI300A). It is not part of the proposed upstream change and will
be dropped before the pull request is opened.

## What this is checking

Triton pins `amdgpu-waves-per-eu` to `N,N`, so LLVM treats the occupancy target
as a hard register budget. When the scheduler's pressure exceeds it the
allocator spills, and scratch traffic inside a hot loop can cost more than the
occupancy being protected. The change compiles the default configuration as
before, and only if spill traffic outweighs everything else in the hot loop does
it try `iterative-minreg` and keep it if a cost model scores it more than 15%
cheaper.

Both gates matter, and gfx942 is why. On the shape from
[ROCm/aiter#4137](https://github.com/ROCm/aiter/issues/4137), `unified_attention`
spills **more** on gfx942 than on gfx950 in absolute terms (96 vs 33), but its
hot loop is 17x larger, so the density is low and the gate declines:

| arch | loop spills | loop slots | spilling dominates | codegen changed |
|---|---|---|---|---|
| gfx950 | 33 | 951 | yes | yes (19.4ms -> 8.4ms) |
| gfx942 | 96 | 16469 | no | no, byte-identical |

A threshold on absolute spill count would have fired harder on gfx942 than on
gfx950, changing codegen on the target that had already improved. That is the
failure mode these runs are meant to catch.

## Expected result

**No shape should move beyond noise on gfx942.** By cross-compilation, every
gfx942 kernel tried so far is byte-identical with the model enabled and
disabled, so runtime cannot change. A shape that does move is the interesting
outcome: either a win that could not be measured without the hardware, or the
first counter-example to the gate.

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

## Running

```bash
cd triton/eval/spill-cost-model
./gfx942_validate.sh /path/to/aiter-src ./gfx942_results
```

Each benchmark runs with the model disabled and enabled, twice, in reversed
order so thermal drift shows up as disagreement between repetitions rather than
as a fake win. Every run gets its own Triton cache so no compile is reused
across configurations. Expect roughly 30-60 minutes depending on the node.

The script covers `gemm_a8wfp4`, `mha`, `extend_attention`,
`unified_attention`, and then the #4137 shape separately, because none of
aiter's own benchmarks exercise it.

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

The last line is a verdict per benchmark, either `no shape moved beyond noise`
or the specific shapes that changed.

## Individual tools

Each runs standalone if the full sweep is more than needed:

```bash
# Per-kernel decisions for any script, for both arches. Cross-compiles, so it
# works on either machine and needs no device.
TRITON_ALWAYS_COMPILE=1 python xarch_check.py out.csv <script.py> [args...]

# Compile-time overhead of the search, per arch.
TRITON_ALWAYS_COMPILE=1 python xarch_time.py <script.py> [args...]

# Just the #4137 shape.
TRITON_HIP_USE_SPILL_COST_MODEL=1 python repro_aiter_unified_attention_perf.py \
    --ua-debug-json ua_debug_qwen3_5_397b_prefill.json
```

`TRITON_ALWAYS_COMPILE=1` is needed for the cross-arch tools so the on-disk
cache does not hand back a kernel compiled under the other configuration.

## Knobs

| variable | default | meaning |
|---|---|---|
| `TRITON_HIP_USE_SPILL_COST_MODEL` | 1 | enable the model; 0 restores current behaviour exactly |
| `TRITON_HIP_DUMP_SPILL_COST_MODEL` | 0 | print the cost of the default and each candidate |

## Compile-time cost

The only way gfx942 is affected. A kernel that passes the gate pays one extra
codegen run; Triton caches compiled kernels on disk, so this is paid once per
kernel rather than per run.

| case | overhead |
|---|---|
| kernels that do not pass the gate | ~3%, the assembly scan alone |
| gfx950 `unified_attention` (searches, wins) | +12% |
| gfx942 `gemm_a8wfp4` (searches, keeps default) | +28% |

Measured with three repetitions, taking the minimum.
