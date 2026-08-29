#!/usr/bin/env python3
"""GPU-free verification for the uniform-decode prefill guard overlay."""

from __future__ import annotations

import hashlib
import os
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

BASE_IMAGE_ID = "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
SOURCE_ROOT = Path("/opt/glm53-src/vllm")
RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
B12X_RELATIVE = Path("vllm/v1/attention/backends/mla/b12x_mla_sparse.py")
RUNNER_SHA256 = "d009ae0590d81d4b9f0da91356b4205995701b6c7f38c3d7e9bd0d98d2787f1a"
B12X_STABLE_SHA256 = (
    "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_sources() -> None:
    installed_root = Path(sysconfig.get_paths()["purelib"])
    for relative in (RUNNER_RELATIVE, B12X_RELATIVE):
        source = SOURCE_ROOT / relative
        installed = installed_root / relative
        require(source.is_file(), f"missing source file: {source}")
        require(installed.is_file(), f"missing installed file: {installed}")
        require(source.read_bytes() == installed.read_bytes(), f"source drift: {relative}")

    runner = (SOURCE_ROOT / RUNNER_RELATIVE).read_bytes()
    b12x = (SOURCE_ROOT / B12X_RELATIVE).read_bytes()
    require(
        hashlib.sha256(runner).hexdigest() == RUNNER_SHA256,
        "patched runner digest mismatch",
    )
    require(
        hashlib.sha256(b12x).hexdigest() == B12X_STABLE_SHA256,
        "stable fused B12X DCP metadata behavior changed",
    )

    runner_text = runner.decode()
    b12x_text = b12x.decode()
    require(
        "compute_iteration_details(scheduler_output)" in runner_text
        and "force_uniform_decode=force_uniform_decode" in runner_text,
        "scheduler-output uniform-decode prefill guard is missing",
    )
    require(
        """self.supports_draft_decode_metadata_update = (
            self.requires_glm_next_selector_metadata
        )"""
        in b12x_text,
        "stable fused draft metadata capability is missing",
    )
    require(
        "self.requires_glm_next_selector_metadata and self.dcp_world_size == 1"
        not in b12x_text,
        "rejected DCP metadata-fusion disablement is present",
    )
    require(
        os.environ.get("GLM53_UNIFORM_DECODE_GUARD_BASE_IMAGE_ID") == BASE_IMAGE_ID,
        "overlay base image ID mismatch",
    )


class FakeCachedRequests:
    def __init__(self, context_req_ids: set[str]) -> None:
        self.context_req_ids = context_req_ids

    def is_context_phase(self, req_id: str) -> bool:
        return req_id in self.context_req_ids


def scheduler_output(
    *,
    new_req_ids: tuple[str, ...] = (),
    cached_context_req_ids: tuple[str, ...] = (),
    scheduled_tokens: dict[str, int],
) -> SimpleNamespace:
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id=req_id) for req_id in new_req_ids
        ],
        scheduled_cached_reqs=FakeCachedRequests(set(cached_context_req_ids)),
        num_scheduled_tokens=scheduled_tokens,
        scheduled_encoder_input_stats=None,
    )


def classify(runner_type, output: SimpleNamespace, *, num_reqs: int) -> bool:
    force = runner_type._compute_force_uniform_decode(output, is_hybrid=True)
    return runner_type._is_uniform_decode(
        max_num_scheduled_tokens=4,
        uniform_decode_query_len=4,
        num_tokens=4 * num_reqs,
        num_reqs=num_reqs,
        force_uniform_decode=force,
    )


def verify_runtime_contracts() -> None:
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn
    from vllm.v1.attention.backends.mla import b12x_mla_sparse
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    require(
        gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(None, None)
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "GDN must remain UNIFORM_BATCH",
    )
    require(
        b12x_mla_sparse.B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support(
            None, None
        )
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "GLM B12X must remain UNIFORM_BATCH",
    )

    fresh = scheduler_output(new_req_ids=("fresh",), scheduled_tokens={"fresh": 4})
    require(not classify(GPUModelRunner, fresh, num_reqs=1), "fresh K+1 prefill passed")

    chunked = scheduler_output(
        cached_context_req_ids=("chunked",),
        scheduled_tokens={"chunked": 4},
    )
    require(not classify(GPUModelRunner, chunked, num_reqs=1), "chunked prefill passed")

    mixed = scheduler_output(
        new_req_ids=("prefill",),
        scheduled_tokens={"prefill": 4, "decode": 4},
    )
    require(
        not classify(GPUModelRunner, mixed, num_reqs=2),
        "mixed prefill/decode passed",
    )

    decode = scheduler_output(scheduled_tokens={"decode": 4})
    require(classify(GPUModelRunner, decode, num_reqs=1), "true decode was rejected")
    require(
        GPUModelRunner._compute_force_uniform_decode(decode, is_hybrid=False) is None,
        "non-hybrid classification stopped deferring to the shape heuristic",
    )
    require(
        GPUModelRunner._is_uniform_decode(
            max_num_scheduled_tokens=1,
            uniform_decode_query_len=4,
            num_tokens=1,
            num_reqs=1,
            force_uniform_decode=True,
        ),
        "forced capture override stopped being authoritative",
    )


def main() -> int:
    verify_sources()
    verify_runtime_contracts()
    print(
        "PASS upstream uniform-decode prefill guard; fused DCP metadata preserved; "
        "GDN UNIFORM_BATCH; effective FULL_DECODE_ONLY"
    )
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # This stack has noisy GPU-extension weakref finalizers without a driver.
    os._exit(exit_code)
