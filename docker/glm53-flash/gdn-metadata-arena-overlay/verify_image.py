#!/usr/bin/env python3
"""GPU-free verification for the persistent GDN metadata arena."""

from __future__ import annotations

import hashlib
import os
import sysconfig
from pathlib import Path

import torch

BASE_IMAGE_ID = "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
SOURCE_ROOT = Path("/opt/glm53-src/vllm")
GDN_RELATIVE = Path("vllm/v1/attention/backends/gdn_attn.py")
RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
GDN_SHA256 = "31a3e760bf086712862469917bd23355e04ec402b7dfb793ae8e5cb45d9b8276"
RUNNER_SHA256 = "1d086b47d4b10c1a9566ea66a4d6fb8becf676a1ec44be83c9265e72391e103e"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_sources() -> None:
    installed_root = Path(sysconfig.get_paths()["purelib"])
    source = SOURCE_ROOT / GDN_RELATIVE
    installed = installed_root / GDN_RELATIVE
    runner = SOURCE_ROOT / RUNNER_RELATIVE
    installed_runner = installed_root / RUNNER_RELATIVE
    require(source.is_file(), f"missing source file: {source}")
    require(installed.is_file(), f"missing installed file: {installed}")
    require(source.read_bytes() == installed.read_bytes(), "installed GDN drift")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    require(digest == GDN_SHA256, "patched GDN digest mismatch")
    require(runner.read_bytes() == installed_runner.read_bytes(), "installed runner drift")
    require(
        hashlib.sha256(runner.read_bytes()).hexdigest() == RUNNER_SHA256,
        "Phase A runner digest mismatch",
    )
    require(
        "GLM53_CUDAGRAPH_DISPATCH" in runner.read_text(),
        "Phase A graph dispatch guard is missing",
    )
    text = source.read_text()
    require("_PersistentGDNMetadataArena" in text, "persistent arena is missing")
    require("self.arena.stage_causal_conv" in text, "causal-conv arena is unused")
    require(
        "compute_causal_conv1d_metadata(" not in text,
        "request-shaped causal-conv allocation remains",
    )
    require(
        os.environ.get("GLM53_GDN_ARENA_BASE_IMAGE_ID") == BASE_IMAGE_ID,
        "Phase B base image ID mismatch",
    )


def verify_pointer_stability() -> None:
    from vllm.v1.attention.backends import gdn_attn

    arena = gdn_attn._PersistentGDNMetadataArena(
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        num_spec=3,
        device=torch.device("cpu"),
    )
    fields = (
        "query_start_loc",
        "seq_lens",
        "state_indices",
        "has_initial_state",
        "chunk_indices",
        "chunk_offsets",
        "batch_ptr",
        "token_chunk_offset_ptr",
        "spec_sequence_masks",
        "num_accepted_tokens",
        "spec_query_start_loc",
        "non_spec_query_start_loc",
        "spec_state_indices",
        "non_spec_state_indices",
        "spec_token_indices",
        "non_spec_token_indices",
    )
    pointers = {field: getattr(arena, field).data_ptr() for field in fields}
    changed_shapes = (
        [1],
        [3],
        [4096],
        [32768],
        [1] * 8,
        [1, 32767],
        [4] * 8,
        [1, 3, 0, 0, 0, 0, 0, 0],
        [256, 128, 64, 32],
    )
    for query_lens in changed_shapes:
        lens = torch.tensor(query_lens, dtype=torch.int32)
        starts = torch.empty(len(query_lens) + 1, dtype=torch.int32)
        starts[0] = 0
        torch.cumsum(lens, dim=0, out=starts[1:])
        arena.stage(arena.query_start_loc, starts)
        arena.stage(arena.seq_lens, lens)
        arena.stage_causal_conv(starts)
        require(
            pointers == {field: getattr(arena, field).data_ptr() for field in fields},
            f"metadata pointer changed for shape {query_lens}",
        )


def verify_runtime_contract() -> None:
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn

    require(
        gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(None, None)
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "Phase B must not claim mixed FULL support",
    )


def main() -> int:
    verify_sources()
    verify_pointer_stability()
    verify_runtime_contract()
    print(
        "PASS GLM Phase B: persistent fixed-address GDN metadata; "
        "UNIFORM_BATCH retained; mixed FULL unclaimed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
