#!/usr/bin/env python3
"""GPU-free regression verifier for GLM5Next MTP B12X draft routing."""

from __future__ import annotations

import hashlib
import os
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

import torch

BASE_IMAGE_ID = "sha256:3cb5acb17d33c661f70876fad1159637797f28305f109ea4b5088894116cd86b"
SOURCE_RELATIVE = Path("vllm/v1/worker/gpu/spec_decode/eagle/utils.py")
SOURCE_ROOT = Path("/opt/glm53-src/vllm")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


@dataclass
class AttentionConfig:
    backend: object


@dataclass
class DraftModelConfig:
    architectures: list[str]


@dataclass
class SpeculativeConfig:
    draft_model_config: DraftModelConfig
    attention_backend: object | None = None
    moe_backend: object | None = None
    kv_cache_dtype: str | None = None


@dataclass
class ParallelConfig:
    decode_context_parallel_size: int
    cp_kv_cache_interleave_size: int


@dataclass
class DummyConfig:
    speculative_config: SpeculativeConfig
    attention_config: AttentionConfig
    parallel_config: ParallelConfig
    kernel_config: object
    cache_config: object


def verify_routing() -> None:
    from vllm.models.glm5next.nvidia import attention as glm_attention
    from vllm.v1.attention.backends.mla.b12x_mla_sparse import (
        B12xGLM5NextMLASparseBackend,
        B12xGLM5NextMLASparseMetadataBuilder,
    )
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        _make_eagle_draft_vllm_config,
        _resolve_eagle_draft_attention_backend,
    )

    parallel = ParallelConfig(4, 4)
    kernel = object()
    cache = object()
    config = DummyConfig(
        speculative_config=SpeculativeConfig(
            DraftModelConfig(["Glm5NextMTPModel"])
        ),
        attention_config=AttentionConfig(AttentionBackendEnum.B12X),
        parallel_config=parallel,
        kernel_config=kernel,
        cache_config=cache,
    )
    require(
        _resolve_eagle_draft_attention_backend(config) == AttentionBackendEnum.B12X,
        "GLM5Next MTP did not inherit the target B12X backend",
    )
    draft = _make_eagle_draft_vllm_config(config)
    require(
        draft.attention_config.backend == AttentionBackendEnum.B12X,
        "draft config discarded B12X",
    )
    require(draft.parallel_config is parallel, "draft routing changed DCP config")
    require(
        draft.parallel_config.decode_context_parallel_size == 4
        and draft.parallel_config.cp_kv_cache_interleave_size == 4,
        "draft routing did not preserve DCP4/C4",
    )
    require(draft.kernel_config is kernel, "draft routing changed kernel config")
    require(draft.cache_config is cache, "draft routing changed fp8_ds_mla cache config")

    selected = glm_attention._select_sparse_backend(draft, None)
    require(
        selected is B12xGLM5NextMLASparseBackend,
        "GLM sparse MLA did not select its B12X backend",
    )
    require(512 in selected.get_supported_head_sizes(), "B12X rejected head_size=512")
    require(
        selected.get_builder_cls() is B12xGLM5NextMLASparseMetadataBuilder,
        "GLM MTP did not receive the DCP-safe B12X metadata builder",
    )

    spec = MLAAttentionSpec(
        2304,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        cache_dtype_str="fp8_ds_mla",
    )
    customized = selected.customize_spec(spec)
    require(customized.head_size == 512, "customized MTP head size changed")
    require(customized.cache_dtype_str == "fp8_ds_mla", "MTP KV dtype changed")
    require(customized.state_content_bytes == 528, "packed C4 state bytes missing")
    require(customized.page_tail_bytes_per_token == 33, "pooled-index tail missing")
    require(customized.model_version == "glm5_next", "GLM cache metadata missing")

    explicit = AttentionBackendEnum.TRITON_MLA
    config.speculative_config.attention_backend = explicit
    require(
        _resolve_eagle_draft_attention_backend(config) == explicit,
        "explicit draft backend was not respected",
    )
    config.speculative_config.attention_backend = None
    config.speculative_config.draft_model_config.architectures = ["OtherMTPModel"]
    require(
        _resolve_eagle_draft_attention_backend(config) is None,
        "target backend leaked into an unrelated draft architecture",
    )


def verify_sources() -> None:
    source = SOURCE_ROOT / SOURCE_RELATIVE
    installed = Path(sysconfig.get_paths()["purelib"]) / SOURCE_RELATIVE
    require(source.is_file(), f"missing source {source}")
    require(installed.is_file(), f"missing installed module {installed}")
    require(source.read_bytes() == installed.read_bytes(), "source/install patch mismatch")
    text = source.read_text()
    for token in (
        "def _resolve_eagle_draft_attention_backend",
        '"Glm5NextMTPModel" in draft_architectures',
        "backend=_resolve_eagle_draft_attention_backend(vllm_config)",
    ):
        require(token in text, f"missing patch contract: {token}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    require(
        digest == os.environ.get("GLM53_MTP_ROUTING_SOURCE_SHA256"),
        f"patched source digest mismatch: {digest}",
    )
    require(
        os.environ.get("GLM53_MTP_OVERLAY_BASE_IMAGE_ID") == BASE_IMAGE_ID,
        "overlay base image ID mismatch",
    )


def main() -> int:
    verify_sources()
    verify_routing()
    print(
        "PASS GLM5NextMTP B12X head_size=512 sparse DCP4 "
        "fp8_ds_mla C4=528+33"
    )
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    # Some GPU extension registrations in this pinned vLLM/Torch stack have
    # noisy weakref finalizers when imported without a CUDA driver. The checks
    # above are complete, so avoid teardown-only errors in this GPU-free test.
    os._exit(exit_code)
