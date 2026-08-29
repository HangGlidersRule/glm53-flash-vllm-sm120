#!/usr/bin/env python3
"""Pad block-FP8 CUTLASS output rows to its 128-element scale tile."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RELATIVE = Path("vllm/model_executor/kernels/linear/scaled_mm/cutlass.py")
BEFORE_SHA256 = "d01b6fe09e3c3fa3991045f6ac7b469a58a550c56426ffd8900badbbe7e5355b"

OLD = """\
class CutlassFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        act_scale_descriptor = config.activation_quant_key.scale
"""

NEW = """\
class CutlassFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        self.logical_output_size = config.weight_shape[0]
        act_scale_descriptor = config.activation_quant_key.scale
"""

APPLY_ANCHOR = """\
    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
"""

APPLY_REPLACEMENT = """\
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        params = self._get_layer_params(layer)
        pad_n = -params.weight.shape[0] % 128
        if pad_n:
            padded_weight = torch.nn.functional.pad(
                params.weight, (0, 0, 0, pad_n), value=0.0
            )
            replace_parameter(layer, params.WEIGHT, padded_weight.data)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        output = super().apply_weights(layer, x, bias=None, **kwargs)
        output = output[..., : self.logical_output_size].contiguous()
        if bias is not None:
            output = output + bias
        return output

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    args = parser.parse_args()
    path = args.source_root / RELATIVE
    original = path.read_bytes()
    actual = hashlib.sha256(original).hexdigest()
    if actual != BEFORE_SHA256:
        raise RuntimeError(f"{RELATIVE} sha256 {actual}, expected {BEFORE_SHA256}")
    text = original.decode()
    if text.count(OLD) != 1 or text.count(APPLY_ANCHOR) != 1:
        raise RuntimeError("CUTLASS block-FP8 patch anchors are not unique")
    text = text.replace(OLD, NEW).replace(APPLY_ANCHOR, APPLY_REPLACEMENT)
    path.write_text(text)
    print(f"patched {RELATIVE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
