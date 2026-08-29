#!/usr/bin/env python3
"""GPU-free verification for the GLM MTP3/DCP metadata overlay."""

from __future__ import annotations

import hashlib
import os
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BASE_IMAGE_ID = "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
SOURCE_ROOT = Path("/opt/glm53-src/vllm")
B12X_RELATIVE = Path("vllm/v1/attention/backends/mla/b12x_mla_sparse.py")
RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
SOURCE_SHA256 = {
    B12X_RELATIVE: "93b26f69fc42389c23e5049fa3eff7b90f9cb0d2013934fdfec85d69985b0db6",
    RUNNER_RELATIVE: "c544542178d9056323d1968700cd913935ac0078ac994c69ebd27da606158ec7",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_sources() -> None:
    installed_root = Path(sysconfig.get_paths()["purelib"])
    for relative in (B12X_RELATIVE, RUNNER_RELATIVE):
        source = SOURCE_ROOT / relative
        installed = installed_root / relative
        require(source.is_file(), f"missing source file: {source}")
        require(installed.is_file(), f"missing installed file: {installed}")
        require(source.read_bytes() == installed.read_bytes(), f"source drift: {relative}")
        require(
            hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256[relative],
            f"patched source digest mismatch: {relative}",
        )

    b12x = (SOURCE_ROOT / B12X_RELATIVE).read_text()
    runner = (SOURCE_ROOT / RUNNER_RELATIVE).read_text()
    require(
        "self.requires_glm_next_selector_metadata and self.dcp_world_size == 1"
        in b12x,
        "DCP-safe supports_draft_decode_metadata_update gate is missing",
    )
    require(
        "input_batch.num_computed_tokens_cpu[:num_reqs]" in runner
        and "input_batch.num_prompt_tokens[:num_reqs]" in runner,
        "uniform-decode prompt-state guard is missing",
    )
    require(
        os.environ.get("GLM53_MTP3_DCP_OVERLAY_BASE_IMAGE_ID") == BASE_IMAGE_ID,
        "overlay base image ID mismatch",
    )


def verify_runtime_contracts() -> None:
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn
    from vllm.v1.attention.backends.mla import b12x_mla_sparse
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    require(
        gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(None, None)
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "GDN must remain fail-closed as UNIFORM_BATCH",
    )
    require(
        b12x_mla_sparse.B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support(
            None, None
        )
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "GLM B12X must remain fail-closed as UNIFORM_BATCH",
    )

    runner = object.__new__(GPUModelRunner)
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([8, 0]),
        num_prompt_tokens=np.array([8, 4]),
    )
    classify = runner._is_uniform_decode
    common = {
        "max_num_scheduled_tokens": 4,
        "uniform_decode_query_len": 4,
        "num_tokens": 8,
        "num_reqs": 2,
    }
    require(not classify(**common), "mixed prefill/decode entered the decode graph")
    require(
        classify(**common, force_uniform_decode=True),
        "capture force override stopped being authoritative",
    )

    # DCP4 must use _multi_step_decode, which rebuilds metadata for every draft
    # step. DCP1 retains the existing fused update because its metadata is local.
    init_source = (
        SOURCE_ROOT / B12X_RELATIVE
    ).read_text()
    require(
        "supports_draft_decode_metadata_update = (" in init_source,
        "draft metadata capability assignment is missing",
    )


def main() -> int:
    verify_sources()
    verify_runtime_contracts()
    print(
        "PASS GLM MTP3 DCP4 metadata rebuild; "
        "GDN UNIFORM_BATCH; effective FULL_DECODE_ONLY"
    )
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # This stack has noisy GPU-extension weakref finalizers without a driver.
    os._exit(exit_code)
