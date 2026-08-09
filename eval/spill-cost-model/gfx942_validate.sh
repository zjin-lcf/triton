#!/usr/bin/env bash
# Validate the AMD spill cost model on a gfx942 (MI300/MI300A) node.
#
# Runs each benchmark twice, with the cost model disabled and enabled, in both
# orders so that thermal drift shows up as disagreement between repetitions.
# A separate Triton cache per run keeps a compile from being reused across
# configurations.
#
# Usage:
#   ./gfx942_validate.sh <aiter-checkout> [outdir]
#
# Expects a Triton built from the amd-spill-aware-sched-selection branch to be
# the one on PYTHONPATH / installed in the active environment.

set -uo pipefail

AITER="${1:?usage: gfx942_validate.sh <aiter-checkout> [outdir]}"
OUT="${2:-$PWD/gfx942_results}"
mkdir -p "$OUT"

# The first four are the benchmarks tied to ROCm/aiter#4137. On gfx942 none of
# their kernels passes the dominance gate, so they only ever confirm the model is
# inert; the last two are the kernels `gfx942_sweep.py` found where it does act,
# and are the ones worth timing. bench_gemm_a8wfp4 exits early here because
# MXFP4 needs gfx950.
BENCHES=(
  bench_gemm_a8wfp4.py
  bench_mha.py
  bench_extend_attention.py
  bench_unified_attention.py
  bench_sparse_attention_dsv4.py
  bench_moe.py
)

echo "arch:   $(python -c 'import torch; print(torch.cuda.get_device_properties(0).gcnArchName)' 2>/dev/null || echo unknown)"
echo "triton: $(python -c 'import triton; print(triton.__version__, triton.__file__)')"
echo "aiter:  $AITER"
echo "out:    $OUT"
echo

# Which kernels does the model act on here, and what does it cost to compile?
# This needs no device and is the cheapest signal that something differs.
for bench in "${BENCHES[@]}"; do
  script="$AITER/op_tests/op_benchmarks/triton/$bench"
  [[ -f "$script" ]] || continue
  echo "=== decisions: $bench ==="
  ( cd "$AITER" && TRITON_ALWAYS_COMPILE=1 TRITON_CACHE_DIR="$OUT/cache_dec_$bench" \
      python "$(dirname "$0")/xarch_check.py" "$OUT/decisions_$bench.csv" "$script" 2>&1 | tail -n 25 )
  echo
done

# Timed A/B. Two repetitions per benchmark with the order reversed.
for bench in "${BENCHES[@]}"; do
  script="$AITER/op_tests/op_benchmarks/triton/$bench"
  [[ -f "$script" ]] || { echo "skip $bench (not found)"; continue; }
  for rep in 1 2; do
    if [[ $rep == 1 ]]; then order=(0 1); else order=(1 0); fi
    for cm in "${order[@]}"; do
      log="$OUT/${bench%.py}_cm${cm}_r${rep}.txt"
      echo "run $bench cost_model=$cm rep=$rep -> $log"
      ( cd "$AITER" && TRITON_HIP_USE_SPILL_COST_MODEL=$cm \
          TRITON_CACHE_DIR="$OUT/cache_${bench}_${cm}_${rep}" \
          timeout -s INT 3600 python "$script" > "$log" 2>&1 )
      echo "  exit=$?"
    done
  done
done

# The exact shape from ROCm/aiter#4137, which is where gfx950 regressed. The
# aiter benchmarks above never hit it, so it is measured separately.
HERE="$(cd "$(dirname "$0")" && pwd)"
UA_JSON="$HERE/ua_debug_qwen3_5_397b_prefill.json"
if [[ -f "$UA_JSON" ]]; then
  echo
  echo "=== ROCm/aiter#4137 shape ==="
  for rep in 1 2; do
    if [[ $rep == 1 ]]; then order=(0 1); else order=(1 0); fi
    for cm in "${order[@]}"; do
      printf 'cost_model=%s rep=%s  ' "$cm" "$rep"
      TRITON_HIP_USE_SPILL_COST_MODEL=$cm TRITON_CACHE_DIR="$OUT/cache_ua_${cm}_${rep}" \
        timeout -s INT 1800 python "$HERE/repro_aiter_unified_attention_perf.py" \
        --ua-debug-json "$UA_JSON" 2>&1 | grep -E "^unified_attention" \
        | tee -a "$OUT/issue4137_cm${cm}_r${rep}.txt" || echo "FAILED (see log)"
    done
  done
fi

echo
echo "=== comparison ==="
python "$HERE/compare_gfx942.py" "$OUT"

cat <<'EOF'

Note: bench_sparse_attention_dsv4 is autotuned over configs whose top two are
within 3% of each other, so its end-to-end number moves by up to 15% between
runs on which config the autotuner lands, with the model disabled as well as
enabled. If it is flagged above, pin the configs before concluding anything:

  for cm in 0 1; do
    TRITON_HIP_USE_SPILL_COST_MODEL=$cm TRITON_CACHE_DIR=/tmp/pin_$cm \
      python gfx942_pin_config.py --num-q 8192 --topk 1024
  done
EOF
