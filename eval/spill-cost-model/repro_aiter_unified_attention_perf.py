#!/usr/bin/env python3
"""Standalone AITER unified_attention performance repro.

Usage:
    python repro_aiter_unified_attention_perf.py \
      --ua-debug-json ua_debug_qwen3_5_397b_prefill.json

This script expects an installed AITER environment. It reconstructs the tensor
shapes, strides, sequence metadata, and launch arguments from a UA_DEBUG JSON
dump, then benchmarks the currently installed AITER unified_attention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import triton
import aiter

import aiter.ops.triton._triton_kernels.attention.unified_attention as ua_kernel_mod
from aiter.ops.triton.attention.unified_attention import unified_attention
from aiter.ops.triton.utils.types import e4m3_dtype


def _dtype_from_debug(name: str):
    if name in ("float8_e4m3fn", "fp8"):
        return e4m3_dtype
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float16", "fp16"):
        return torch.float16
    if name in ("float32", "fp32"):
        return torch.float32
    if name == "int32":
        return torch.int32
    if name in ("uint8", "nvfp4"):
        return torch.uint8
    raise ValueError(f"Unsupported debug dtype: {name}")


def _file_sha256(path):
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        return f"<error: {exc}>"


def _print_env():
    wrapper_mod = sys.modules.get(unified_attention.__module__)
    wrapper_file = getattr(wrapper_mod, "__file__", None)
    kernel_file = getattr(ua_kernel_mod, "__file__", None)

    print("env")
    print(f"  python={sys.version.split()[0]}")
    print(
        "  torch="
        f"{torch.__version__} hip={getattr(torch.version, 'hip', None)} "
        f"cuda={getattr(torch.version, 'cuda', None)}"
    )
    print(f"  triton={getattr(triton, '__version__', '<unknown>')}")
    print(f"  aiter_file={getattr(aiter, '__file__', None)}")
    print(f"  ua_wrapper_file={wrapper_file}")
    print(f"  ua_wrapper_sha256={_file_sha256(wrapper_file)}")
    print(f"  ua_kernel_file={kernel_file}")
    print(f"  ua_kernel_sha256={_file_sha256(kernel_file)}")


def _empty_or_zero_from_debug(summary, *, device, random=False):
    shape = summary["shape"]
    stride = summary["stride"]
    dtype = _dtype_from_debug(summary["dtype"])
    tensor = torch.empty_strided(shape, stride, dtype=dtype, device=device)

    if random and dtype == e4m3_dtype:
        tensor.copy_(torch.randn(shape, dtype=torch.bfloat16, device=device).to(dtype))
    elif random and dtype == torch.uint8:
        tensor.random_(0, 16)
    elif random:
        tensor.normal_()
    else:
        tensor.zero_()
    return tensor


def _tensor_from_values(summary, *, device):
    if "values" not in summary:
        raise ValueError(f"Debug tensor {summary['shape']} did not include values")
    return torch.tensor(
        summary["values"], dtype=_dtype_from_debug(summary["dtype"]), device=device
    )


def _scale_from_debug(summary, *, device):
    if summary is None:
        return None
    dtype = _dtype_from_debug(summary["dtype"])
    if "values" in summary:
        return torch.tensor(summary["values"], dtype=dtype, device=device)
    return torch.ones(summary["shape"], dtype=dtype, device=device)


def _make_inputs(record, *, device, seed: int, random_kv: bool):
    torch.manual_seed(seed)
    tensors = record["tensors"]
    meta = record["common"]

    q = _empty_or_zero_from_debug(tensors["q"], device=device, random=True)
    k = _empty_or_zero_from_debug(tensors["k"], device=device, random=random_kv)
    v = _empty_or_zero_from_debug(tensors["v"], device=device, random=random_kv)
    out = _empty_or_zero_from_debug(tensors["out"], device=device, random=False)

    qq_bias = None
    if tensors.get("qq_bias") is not None and "values" in tensors["qq_bias"]:
        qq_bias = _tensor_from_values(tensors["qq_bias"], device=device)

    return dict(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=_tensor_from_values(tensors["cu_seqlens_q"], device=device),
        max_seqlen_q=meta["max_seqlen_q"],
        seqused_k=_tensor_from_values(tensors["seqused_k"], device=device),
        max_seqlen_k=meta["max_seqlen_k"],
        softmax_scale=meta["softmax_scale"],
        causal=meta["causal"],
        window_size=tuple(meta["window_size"]),
        block_table=_tensor_from_values(tensors["block_table"], device=device),
        softcap=meta["softcap"],
        q_descale=_scale_from_debug(tensors["q_descale"], device=device),
        k_descale=_scale_from_debug(tensors["k_descale"], device=device),
        v_descale=_scale_from_debug(tensors["v_descale"], device=device),
        q_scales=_scale_from_debug(tensors.get("q_scales"), device=device),
        alibi_slopes=_scale_from_debug(tensors.get("alibi_slopes"), device=device),
        output_scale=_scale_from_debug(tensors.get("output_scale"), device=device),
        qq_bias=qq_bias,
        sinks=_scale_from_debug(tensors.get("sinks"), device=device),
        shuffled_kv_cache=meta["shuffled_kv_cache"],
        skip_reduce=meta["skip_reduce"],
    )


def _time_ms(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    t = torch.tensor(times, dtype=torch.float64)
    return {
        "mean": t.mean().item(),
        "p50": t.median().item(),
        "min": t.min().item(),
        "max": t.max().item(),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce AITER unified_attention perf from a UA_DEBUG JSON dump."
    )
    parser.add_argument(
        "--ua-debug-json",
        required=True,
        help="Path to a saved UA_DEBUG JSON object.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--random-kv",
        action="store_true",
        help="Random-fill K/V instead of the default zero fill.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    record = json.loads(Path(args.ua_debug_json).read_text())
    device = torch.device(args.device)

    _print_env()
    common = _make_inputs(
        record, device=device, seed=args.seed, random_kv=args.random_kv
    )
    meta = record["common"]
    print(
        "shape "
        f"path={record.get('selected_path')} "
        f"q={tuple(common['q'].shape)} "
        f"k={tuple(common['k'].shape)} k_stride={tuple(common['k'].stride())} "
        f"cu_q={common['cu_seqlens_q'].detach().cpu().tolist()} "
        f"seqused_k={common['seqused_k'].detach().cpu().tolist()} "
        f"block_table={tuple(common['block_table'].shape)} "
        f"max_q={meta['max_seqlen_q']} max_k={meta['max_seqlen_k']}"
    )

    def fn():
        try:
            return unified_attention(**common, debug=False)
        except TypeError:
            return unified_attention(**common)

    result = _time_ms(fn, warmup=args.warmup, iters=args.iters)
    print("name,mean_ms,p50_ms,min_ms,max_ms")
    print(
        "unified_attention,"
        f"{result['mean']:.4f},{result['p50']:.4f},"
        f"{result['min']:.4f},{result['max']:.4f}"
    )


if __name__ == "__main__":
    main()
