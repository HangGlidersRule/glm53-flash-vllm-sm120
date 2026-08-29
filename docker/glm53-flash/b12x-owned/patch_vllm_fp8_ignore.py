#!/usr/bin/env python3
"""Honor GLM-5.3 checkpoint FP8 exclusions after runtime wrapper rewrites."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


SOURCE_RELATIVE = Path("vllm/model_executor/layers/quantization/fp8.py")
SOURCE_BEFORE_SHA256 = (
    "2be6e530b0a9ba4388b17db3a810b7dbd0bf493846b8549e0c7a41e01d026dc9"
)
SOURCE_AFTER_SHA256 = (
    "1e964854893b2efc7e559d0cb5c611744db5c0ba99cbbc1d25d8c28a5eb80d5f"
)

ANCHOR = '''logger = init_logger(__name__)


class Fp8Config(QuantizationConfig):
'''

REPLACEMENT = '''logger = init_logger(__name__)


def _is_checkpoint_module_ignored(
    prefix: str,
    ignored_layers: list[str],
    fused_mapping: dict[str, list[str]],
    match_mode: Literal["exact", "substring", "suffix"],
) -> bool:
    """Match checkpoint ignore names after GLM wrapper and fusion rewrites."""
    if is_layer_skipped(
        prefix=prefix,
        ignored_layers=ignored_layers,
        fused_mapping=fused_mapping,
        match_mode=match_mode,
    ):
        return True

    # GLM-5.3 checkpoint names are rooted at ``model``. The native text
    # wrapper uses ``model`` directly, while the multimodal wrapper constructs
    # it below ``language_model.model``. An older wrapper used
    # ``model.language_model``. Remove only those known wrappers.
    def checkpoint_name(name: str) -> str:
        for runtime_root in ("language_model.model.", "model.language_model."):
            if name.startswith(runtime_root):
                return f"model.{name.removeprefix(runtime_root)}"
        marker = ".model.layers."
        if marker in name:
            _, layers = name.split(marker, 1)
            return f"model.layers.{layers}"
        return name

    checkpoint_prefix = checkpoint_name(prefix)
    checkpoint_ignored = [checkpoint_name(name) for name in ignored_layers]
    if is_layer_skipped(
        prefix=checkpoint_prefix,
        ignored_layers=checkpoint_ignored,
        fused_mapping=fused_mapping,
        match_mode=match_mode,
    ):
        return True

    # The runtime packs the six BF16 KDA projections into one linear. The
    # official checkpoint marks both its fused mapping name and every shard.
    parent, _, leaf = checkpoint_prefix.rpartition(".")
    if leaf not in {"in_proj_qkvgfab", "in_proj_qkvbfg_a"}:
        return False
    ignored = set(checkpoint_ignored)
    if f"{parent}.fused_qkvbfg_a_proj" in ignored:
        return True
    return all(
        f"{parent}.{shard}" in ignored
        for shard in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")
    )


class Fp8Config(QuantizationConfig):
'''

OLD_CALL = """            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
                match_mode=self.ignored_layers_match_mode,
            ):
"""

NEW_CALL = """            if _is_checkpoint_module_ignored(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
                match_mode=self.ignored_layers_match_mode,
            ):
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch(root: Path) -> str:
    source = root / SOURCE_RELATIVE
    before = sha256(source)
    if SOURCE_AFTER_SHA256 and before == SOURCE_AFTER_SHA256:
        return before
    if before != SOURCE_BEFORE_SHA256:
        raise RuntimeError(
            f"{source} sha256 {before}, expected {SOURCE_BEFORE_SHA256}"
        )

    text = source.read_text()
    if text.count(ANCHOR) != 1:
        raise RuntimeError("FP8 config insertion anchor is not unique")
    if text.count(OLD_CALL) != 2:
        raise RuntimeError("expected linear and routed-expert FP8 skip calls")
    text = text.replace(ANCHOR, REPLACEMENT, 1).replace(OLD_CALL, NEW_CALL)
    source.write_text(text)

    after = sha256(source)
    if SOURCE_AFTER_SHA256 and after != SOURCE_AFTER_SHA256:
        raise RuntimeError(
            f"{source} patched sha256 {after}, expected {SOURCE_AFTER_SHA256}"
        )
    return after


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(patch(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
