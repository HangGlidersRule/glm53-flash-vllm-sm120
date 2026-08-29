#!/usr/bin/env python3
"""Patch vLLM's shared EAGLE/MTP loader to retain B12X for GLM5Next MTP."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

SOURCE_RELATIVE = Path("vllm/v1/worker/gpu/spec_decode/eagle/utils.py")
SOURCE_BEFORE_SHA256 = (
    "b9796bc27c7179367bc8a5da0cd8ef296571cb63f85648369aadecc18d25a27a"
)

OLD = """\
def _make_eagle_draft_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None

    if speculative_config.moe_backend is not None:
"""

NEW = """\
def _resolve_eagle_draft_attention_backend(vllm_config: VllmConfig):
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    if speculative_config.attention_backend is not None:
        return speculative_config.attention_backend

    # GLM5Next MTP uses the same sparse MLA recipe and packed cache geometry as
    # the target. Preserve an explicitly selected target backend so the draft
    # gets B12X's GLM metadata builder and cache-spec customization.
    draft_model_config = speculative_config.draft_model_config
    draft_architectures = set(
        getattr(draft_model_config, "architectures", ()) or ()
    )
    if "Glm5NextMTPModel" in draft_architectures:
        return vllm_config.attention_config.backend
    return None


def _make_eagle_draft_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None

    if speculative_config.moe_backend is not None:
"""

OLD_BACKEND = """\
        attention_config=replace(
            vllm_config.attention_config,
            backend=speculative_config.attention_backend,
        ),
"""

NEW_BACKEND = """\
        attention_config=replace(
            vllm_config.attention_config,
            backend=_resolve_eagle_draft_attention_backend(vllm_config),
        ),
"""


def patch(root: Path) -> str:
    source = root / SOURCE_RELATIVE
    if not source.is_file():
        raise RuntimeError(f"missing vLLM source: {source}")
    before = source.read_bytes()
    actual = hashlib.sha256(before).hexdigest()
    if actual != SOURCE_BEFORE_SHA256:
        raise RuntimeError(
            f"unexpected {SOURCE_RELATIVE} sha256 {actual}; "
            f"expected {SOURCE_BEFORE_SHA256}"
        )
    text = before.decode()
    if text.count(OLD) != 1 or text.count(OLD_BACKEND) != 1:
        raise RuntimeError("draft backend patch anchors are not unique")
    text = text.replace(OLD, NEW).replace(OLD_BACKEND, NEW_BACKEND)
    source.write_text(text)
    return hashlib.sha256(source.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(patch(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
