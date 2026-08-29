#!/usr/bin/env python3
"""Verify GLM-5.3 BF16 exclusions and an eligible B12X FP8 linear on SM12x."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


INPUT_SIZE = 4096
OUTPUT_SIZES = (8192, 8192, 8192, 64, 128, 128)
WEIGHT_NAMES = ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")
CHECKPOINT_PREFIX = "model.language_model.layers.0.self_attn"
IGNORE_PREFIX = "model.layers.0.self_attn"
RUNTIME_PREFIXES = (
    "model.layers.0.self_attn.in_proj_qkvgfab",
    "language_model.model.layers.0.self_attn.in_proj_qkvgfab",
)
ELIGIBLE_PREFIX = "model.layers.0.mlp.experts.0.gate_up_proj"


def load_contract(model: Path) -> tuple[dict, dict[str, str]]:
    config = json.loads((model / "config.json").read_text())
    quantization = config["quantization_config"]
    ignored = set(quantization["modules_to_not_convert"])
    required = {
        f"{IGNORE_PREFIX}.{name}" for name in WEIGHT_NAMES
    } | {f"{IGNORE_PREFIX}.fused_qkvbfg_a_proj"}
    missing = sorted(required - ignored)
    if missing:
        raise AssertionError(f"checkpoint ignore list is missing {missing}")
    if quantization["quant_method"] != "fp8":
        raise AssertionError("checkpoint is not serialized FP8")
    if quantization["weight_block_size"] != [128, 128]:
        raise AssertionError("checkpoint is not 128x128 block FP8")

    index = json.loads((model / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    scale_keys = [
        key
        for key in weight_map
        if key.startswith(CHECKPOINT_PREFIX) and "scale" in key
    ]
    if scale_keys:
        raise AssertionError(f"BF16 KDA unexpectedly has FP8 scales: {scale_keys}")
    return quantization, weight_map


def configure_vllm():
    from vllm.config import VllmConfig

    config = VllmConfig()
    config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type="glm5next"),
    )
    config.kernel_config.linear_backend = "b12x"
    return config


def verify_prefix_routing(fp8_config) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear

    probe = ReplicatedLinear(128, 128, bias=False, quant_config=None)
    for prefix in RUNTIME_PREFIXES:
        method = fp8_config.get_quant_method(probe, prefix)
        if type(method).__name__ != "UnquantizedLinearMethod":
            raise AssertionError(f"{prefix} selected {type(method).__name__}")


def verify_real_kda_weights(model: Path, weight_map: dict[str, str], fp8_config) -> None:
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    layer = MergedColumnParallelLinear(
        INPUT_SIZE,
        list(OUTPUT_SIZES),
        bias=False,
        quant_config=fp8_config,
        prefix=RUNTIME_PREFIXES[1],
        disable_tp=True,
    )
    method = type(layer.quant_method).__name__
    if method != "UnquantizedLinearMethod":
        raise AssertionError(f"real KDA layer selected {method}")
    if layer.weight.dtype != torch.bfloat16:
        raise AssertionError(f"real KDA layer weight is {layer.weight.dtype}")

    for shard_id, (name, rows) in enumerate(
        zip(WEIGHT_NAMES, OUTPUT_SIZES, strict=True)
    ):
        key = f"{CHECKPOINT_PREFIX}.{name}.weight"
        with safe_open(
            model / weight_map[key], framework="pt", device="cpu"
        ) as handle:
            weight = handle.get_tensor(key)
        if weight.dtype != torch.bfloat16:
            raise AssertionError(f"{key} is {weight.dtype}, expected torch.bfloat16")
        if tuple(weight.shape) != (rows, INPUT_SIZE):
            raise AssertionError(f"{key} has shape {tuple(weight.shape)}")
        layer.weight.weight_loader(layer.weight, weight.cuda(), shard_id)

    layer.quant_method.process_weights_after_loading(layer)
    output = layer(torch.zeros(1, INPUT_SIZE, dtype=torch.bfloat16, device="cuda"))[0]
    if not output.isfinite().all():
        raise AssertionError("BF16 KDA output is non-finite")


def verify_eligible_b12x(fp8_config) -> str:
    from vllm.model_executor.layers.linear import ReplicatedLinear

    layer = ReplicatedLinear(
        INPUT_SIZE,
        8192,
        bias=False,
        quant_config=fp8_config,
        prefix=ELIGIBLE_PREFIX,
    )
    method = layer.quant_method
    if type(method).__name__ != "Fp8LinearMethod":
        raise AssertionError(f"eligible FP8 layer selected {type(method).__name__}")
    kernel = type(method.fp8_linear).__name__
    if kernel != "B12xFp8BlockScaledMMKernel":
        raise AssertionError(f"eligible FP8 layer selected {kernel}")
    return kernel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        raise RuntimeError(f"SM12x is required, got SM{major}")

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    import vllm.model_executor.layers.linear as linear
    import vllm.model_executor.layers.quantization.fp8 as fp8
    import vllm.model_executor.parameter as parameter

    linear.get_tensor_model_parallel_rank = lambda: 0
    linear.get_tensor_model_parallel_world_size = lambda: 1
    parameter.get_tensor_model_parallel_rank = lambda: 0
    parameter.get_tensor_model_parallel_world_size = lambda: 1
    fp8.validate_fp8_block_shape = lambda *args, **kwargs: None

    quantization, weight_map = load_contract(args.model)
    fp8_config = Fp8Config.from_config(quantization)
    torch.set_default_dtype(torch.bfloat16)
    with set_current_vllm_config(configure_vllm()), torch.device("cuda"):
        verify_prefix_routing(fp8_config)
        verify_real_kda_weights(args.model, weight_map, fp8_config)
        kernel = verify_eligible_b12x(fp8_config)

    print(
        "PASS selective-fp8 "
        "layer0=in_proj_qkvgfab method=UnquantizedLinearMethod dtype=torch.bfloat16 "
        f"eligible={ELIGIBLE_PREFIX} kernel={kernel} linear_backend=b12x"
    )
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
