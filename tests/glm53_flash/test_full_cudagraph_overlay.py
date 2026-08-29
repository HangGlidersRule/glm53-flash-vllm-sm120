from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/official-lmcache-port"
RECEIPT = LANE / "full-cudagraph-failure-receipt.json"
BASE = "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
REJECTED = "sha256:0c9c2f5bacc8c49b71d0da9491deaba756c8614f738d91d6786e3b3d1d37c5c2"


def test_full_cudagraph_native_failure_receipt_is_exact_and_fail_closed():
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["base_image_id"] == BASE
    assert receipt["rejected_experimental_image_id"] == REJECTED
    assert receipt["runtime"] == {
        "model": "GLM-5.3-Flash official FP8 unchanged",
        "tensor_parallel_size": 4,
        "decode_context_parallel_size": 4,
        "cp_kv_cache_interleave_size": 4,
        "num_speculative_tokens": 3,
        "max_model_len": 1048576,
        "max_num_batched_tokens": 4096,
        "max_num_seqs": 8,
        "kv_cache_memory_bytes_per_rank": 4294967296,
        "requested_cudagraph_mode": "FULL",
        "effective_cudagraph_mode": "FULL_DECODE_ONLY",
    }
    assert receipt["capacity"]["kv_cache_tokens"] == 2_243_464
    assert receipt["capacity"]["full_context_concurrency"] == 2.14
    result = receipt["result"]
    assert result["status"] == "rejected-fail-closed"
    assert result["api_ready"] is False
    assert result["oom"] is False
    assert result["full_mode_without_downgrade"] is False
    assert "illegal memory access" in result["error"]
    assert "pooled_indexer.py:463" in result["first_synchronous_site"]


def test_failure_receipt_does_not_overclaim_blocked_scenarios():
    receipt = json.loads(RECEIPT.read_text())
    assert set(receipt["blocked_scenarios"]) == {
        "C1 decode",
        "uniform C8 decode",
        "mixed decode plus chunked prefill",
        "changed request counts and shapes",
        "MTP3 replay",
        "exact coherent completion",
        "LMCache connector registration",
    }
    assert receipt["support_trace"]["sparse_swa"] == "not selected"
    assert "Do not ship" in receipt["decision"]
