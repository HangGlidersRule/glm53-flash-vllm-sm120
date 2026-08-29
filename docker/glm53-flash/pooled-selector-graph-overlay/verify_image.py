#!/usr/bin/env python3
"""GPU-free verification for the graph-safe GLM pooled selector."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import sysconfig
from pathlib import Path

import torch

BASE_IMAGE_ID = (
    "sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7"
)
SOURCE_ROOT = Path("/opt/glm53-src/vllm")
POOLED_RELATIVE = Path("vllm/models/glm5next/nvidia/pooled_indexer.py")
POOLED_SHA256 = "4b51f685e1d93afec74d52767453401a0ab07031ff84bf4e8e8c9d469ad510c3"
PATCH = Path("/usr/local/bin/patch-glm53-pooled-selector-graph")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_patcher():
    loader = importlib.machinery.SourceFileLoader(
        "glm53_selector_patch", str(PATCH)
    )
    spec = importlib.util.spec_from_loader("glm53_selector_patch", loader)
    require(spec is not None and spec.loader is not None, "patcher loader is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_sources() -> None:
    installed_root = Path(sysconfig.get_paths()["purelib"])
    source = SOURCE_ROOT / POOLED_RELATIVE
    installed = installed_root / POOLED_RELATIVE
    require(source.is_file(), f"missing source file: {source}")
    require(installed.is_file(), f"missing installed file: {installed}")
    require(source.read_bytes() == installed.read_bytes(), "installed selector drift")
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == POOLED_SHA256,
        "patched pooled-selector digest mismatch",
    )
    require(
        os.environ.get("GLM53_POOLED_SELECTOR_BASE_IMAGE_ID") == BASE_IMAGE_ID,
        "Phase C base image ID mismatch",
    )

    text = source.read_text()
    forward = text[
        text.index("    def forward(") : text.index(
            "    def snapshot_speculative_interval_starts"
        )
    ]
    for forbidden in (
        "@eager_break_during_capture",
        ".tolist()",
        ".cpu()",
        "prefill_query_lens_cpu",
        "prefill_seq_lens_cpu",
        "run_deepgemm_prefill_topk",
        "query.contiguous()",
    ):
        require(forbidden not in forward, f"captured selector still contains {forbidden}")
    require(
        forward.count("run_paged_topk(") == 1,
        "selector must issue one vectorized paged top-k call",
    )
    require(
        forward.count("_merge_dcp_topk(") == 1,
        "selector must issue one global DCP top-k merge",
    )
    for contract in (
        "_PersistentPooledSelectorArena",
        "arena.stage_replay_metadata(",
        "arena.token_block_table[:live_rows]",
        "parent_stride_pages=self._parent_stride_pages",
        "subpages_per_parent=self._subpages_per_parent",
        "num_decode_requests=num_decodes",
        "shared_page_table=False",
    ):
        require(contract in text, f"missing selector contract: {contract}")


def verify_pointer_stability() -> None:
    patcher = load_patcher()
    namespace = {"torch": torch}
    exec(patcher.ARENA_CLASS, namespace)
    arena = namespace["_PersistentPooledSelectorArena"](
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        pool_table_width=64,
        device=torch.device("cpu"),
    )
    fields = (
        "request_block_table",
        "token_block_table",
        "pool_seq_lens",
        "pool_scores",
        "pool_seq_starts",
        "gather_cu_seq_lens",
        "row_request_ids",
        "prefill_row_starts",
        "prefill_row_ends",
        "prefill_request_ids",
        "prefill_valid",
    )
    pointers = {field: getattr(arena, field).data_ptr() for field in fields}
    shapes = (
        ([1], 1),
        ([1] * 8, 8),
        ([3], 0),
        ([4096], 0),
        ([1, 32767], 1),
        ([1, 3, 0, 0, 0, 0, 0, 0], 1),
        ([256, 128, 64, 32], 0),
    )
    for query_lens, num_decodes in shapes:
        lens = torch.tensor(query_lens, dtype=torch.int32)
        starts = torch.empty(len(query_lens) + 1, dtype=torch.int32)
        starts[0] = 0
        torch.cumsum(lens, dim=0, out=starts[1:])
        row_ids = torch.repeat_interleave(
            torch.arange(len(query_lens), dtype=torch.int32),
            lens.to(dtype=torch.long),
        )
        arena.stage_replay_metadata(
            query_start_loc=starts,
            req_id_per_token=row_ids,
            num_reqs=len(query_lens),
            num_decodes=num_decodes,
            live_rows=int(row_ids.shape[0]),
        )
        require(
            pointers == {field: getattr(arena, field).data_ptr() for field in fields},
            f"selector pointer changed for shape {query_lens}",
        )


def verify_runtime_contract() -> None:
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn

    require(
        gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(None, None)
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "Phase C must not claim mixed FULL support",
    )


def main() -> int:
    verify_sources()
    verify_pointer_stability()
    verify_runtime_contract()
    print(
        "PASS GLM Phase C: fixed-address vectorized pooled selector; "
        "DCP global top-k retained; mixed FULL unclaimed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
