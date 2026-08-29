#!/usr/bin/env python3
"""Qualify vLLM's CUTLASS SM120 block-FP8 GEMM on the live GLM-5.3 shape."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

M_VALUES = (1, 2048)
N = 6288
K = 4096
GROUP = 128
REQUIRED_CUTLASS = "4.6.2"
REQUIRED_CUTLASS_COMMIT = "6c65a175668952f09bcbf66cb97a8de1b734b4a0"
MAX_RELATIVE_RMSE = 0.05
MIN_COSINE = 0.999


def block_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric E4M3 quantization with 128x128 FP32 scales."""
    rows, cols = x.shape
    padded_rows = math.ceil(rows / GROUP) * GROUP
    padded_cols = math.ceil(cols / GROUP) * GROUP
    padded = torch.zeros(
        (padded_rows, padded_cols), dtype=torch.float32, device=x.device
    )
    padded[:rows, :cols] = x.float()
    grouped = padded.view(
        padded_rows // GROUP, GROUP, padded_cols // GROUP, GROUP
    )
    scales = grouped.abs().amax(dim=(1, 3)).div(448.0).clamp_min(1.0e-10)
    expanded = scales.repeat_interleave(GROUP, 0).repeat_interleave(GROUP, 1)
    quantized = (padded / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized[:rows, :cols].contiguous(), scales.contiguous()


def token_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    grouped = x.float().view(rows, cols // GROUP, GROUP)
    scales = grouped.abs().amax(dim=2).div(448.0).clamp_min(1.0e-10)
    quantized = (
        grouped / scales.unsqueeze(2)
    ).clamp(-448, 448).to(torch.float8_e4m3fn)
    # CUTLASS expects the scale matrix in column-major storage.
    column_major = scales.t().contiguous().t()
    return quantized.view_as(x).contiguous(), column_major


def dequantize_weight(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    expanded = scales.repeat_interleave(GROUP, 0).repeat_interleave(GROUP, 1)
    return weight.float() * expanded[: weight.shape[0], : weight.shape[1]]


def load_live_weight(model: Path, layer: int, tp_rank: int) -> torch.Tensor:
    from safetensors import safe_open

    prefix = f"model.language_model.layers.{layer}.self_attn"
    names = [
        f"{prefix}.q_proj.weight",
        f"{prefix}.k_proj.weight",
        f"{prefix}.v_proj.weight",
        f"{prefix}.b_proj.weight",
        f"{prefix}.f_a_proj.weight",
    ]
    values: dict[str, torch.Tensor] = {}
    for shard in sorted(model.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in names:
                if name in handle.keys():
                    values[name] = handle.get_tensor(name)
        if len(values) == len(names):
            break
    missing = sorted(set(names) - values.keys())
    if missing:
        raise RuntimeError(f"missing official tensors: {missing}")

    rank_rows = 8192 // 4
    wide = [
        values[name][tp_rank * rank_rows : (tp_rank + 1) * rank_rows]
        for name in names[:3]
    ]
    beta = values[names[3]][tp_rank * 16 : (tp_rank + 1) * 16]
    fused = torch.cat([*wide, beta, values[names[4]]], dim=0)
    if tuple(fused.shape) != (N, K):
        raise RuntimeError(f"unexpected fused weight shape {tuple(fused.shape)}")
    return fused.contiguous()


def metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | bool]:
    actual_f = actual.float()
    reference_f = reference.float()
    error = actual_f - reference_f
    ref_rms = reference_f.square().mean().sqrt()
    return {
        "max_abs": error.abs().max().item(),
        "relative_rmse": (error.square().mean().sqrt() / ref_rms).item(),
        "cosine": torch.nn.functional.cosine_similarity(
            actual_f.flatten(), reference_f.flatten(), dim=0
        ).item(),
        "nan": bool(torch.isnan(actual_f).any()),
        "inf": bool(torch.isinf(actual_f).any()),
    }


def timed_ms(function, *, warmup: int, repeats: int) -> tuple[float, list[float]]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), samples


def qualify(
    original_weight: torch.Tensor,
    m: int,
    *,
    warmup: int,
    repeats: int,
) -> dict:
    from vllm import _custom_ops as ops

    torch.manual_seed(20260827 + m)
    activation = torch.randn((m, K), device="cuda", dtype=torch.bfloat16)
    weight = original_weight.to(device="cuda", dtype=torch.bfloat16)
    q_activation, activation_scales = token_quantize(activation)
    q_weight, weight_scales = block_quantize(weight)
    physical_n = math.ceil(N / GROUP) * GROUP
    q_weight_padded = torch.nn.functional.pad(
        q_weight, (0, 0, 0, physical_n - N), value=0.0
    )

    def cutlass():
        output = ops.cutlass_scaled_mm(
            q_activation,
            q_weight_padded.t(),
            activation_scales,
            weight_scales.t(),
            torch.bfloat16,
        )
        return output[..., :N].contiguous()

    def cutlass_linear():
        quantized, scales = token_quantize(activation)
        output = ops.cutlass_scaled_mm(
            quantized,
            q_weight_padded.t(),
            scales,
            weight_scales.t(),
            torch.bfloat16,
        )
        return output[..., :N].contiguous()

    def bf16_linear():
        return activation @ weight.t()

    outputs = [cutlass() for _ in range(3)]
    torch.cuda.synchronize()
    dequant_activation = (
        q_activation.float()
        * activation_scales.contiguous().repeat_interleave(GROUP, 1)
    )
    dequant_weight = dequantize_weight(q_weight, weight_scales)
    kernel_reference = dequant_activation @ dequant_weight.t()
    model_reference = activation.float() @ weight.float().t()
    kernel_metrics = metrics(outputs[0], kernel_reference)
    pipeline_metrics = metrics(outputs[0], model_reference)
    deterministic = all(torch.equal(outputs[0], other) for other in outputs[1:])
    median_ms, samples = timed_ms(cutlass, warmup=warmup, repeats=repeats)
    linear_ms, linear_samples = timed_ms(
        cutlass_linear, warmup=warmup, repeats=repeats
    )
    bf16_ms, bf16_samples = timed_ms(bf16_linear, warmup=warmup, repeats=repeats)

    accepted = (
        not kernel_metrics["nan"]
        and not kernel_metrics["inf"]
        and deterministic
        and kernel_metrics["relative_rmse"] <= 0.005
        and kernel_metrics["cosine"] >= 0.99999
        and pipeline_metrics["relative_rmse"] <= MAX_RELATIVE_RMSE
        and pipeline_metrics["cosine"] >= MIN_COSINE
    )
    return {
        "shape": {"m": m, "n": N, "k": K},
        "physical_cutlass_shape": {"m": m, "n": physical_n, "k": K},
        "scale_layout": {
            "activation": [m, K // GROUP],
            "weight": [math.ceil(N / GROUP), K // GROUP],
            "groups": {"activation": [1, GROUP], "weight": [GROUP, GROUP]},
        },
        "kernel_vs_dequantized_fp32": kernel_metrics,
        "pipeline_vs_bf16_inputs_fp32_accumulation": pipeline_metrics,
        "deterministic": deterministic,
        "repeat_runs": 3,
        "cutlass_kernel_latency_ms": {
            "median": median_ms,
            "min": min(samples),
            "max": max(samples),
            "samples": samples,
        },
        "cutlass_quantize_gemm_slice_latency_ms": {
            "median": linear_ms,
            "min": min(linear_samples),
            "max": max(linear_samples),
        },
        "bf16_cublas_linear_latency_ms": {
            "median": bf16_ms,
            "min": min(bf16_samples),
            "max": max(bf16_samples),
        },
        "cutlass_vs_bf16_speedup": bf16_ms / linear_ms,
        "accepted": accepted,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tp-rank", type=int, choices=range(4), default=0)
    parser.add_argument("--m", type=int, action="append", dest="m_values")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        raise RuntimeError("qualification requires a native SM120 CUDA device")
    if args.model:
        original_weight = load_live_weight(args.model, args.layer, args.tp_rank)
        weight_source = f"official-fp8-source-layer-{args.layer}-tp-{args.tp_rank}"
    else:
        generator = torch.Generator().manual_seed(20260827)
        original_weight = torch.randn((N, K), generator=generator, dtype=torch.bfloat16)
        weight_source = "deterministic-synthetic"

    from vllm.utils.deep_gemm import should_use_deepgemm_for_fp8_linear

    deepgemm_supported = should_use_deepgemm_for_fp8_linear(
        torch.bfloat16, (N, K)
    )
    results = [
        qualify(original_weight, m, warmup=args.warmup, repeats=args.repeats)
        for m in (args.m_values or M_VALUES)
    ]
    report = {
        "cutlass": {
            "version": REQUIRED_CUTLASS,
            "commit": REQUIRED_CUTLASS_COMMIT,
            "architecture": "sm_120a",
        },
        "live_projection": "in_proj_qkvgfab",
        "weight_source": weight_source,
        "deepgemm_supported": deepgemm_supported,
        "marlin_comparable": False,
        "b12x_weight_kernel_comparable": False,
        "results": results,
        "accepted": all(result["accepted"] for result in results),
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if args.output:
        args.output.write_text(encoded + "\n")
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
