#!/usr/bin/env python3
"""Fail-closed verifier for the request-shaped B12X cache-seqlens overlay."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
from pathlib import Path
from typing import Mapping

BASE_IMAGE_ID = (
    "sha256:32c3cdc917d649fad0877c3bc96828df1fd00579e3c07ec27ac6b2427476beff"
)
VLLM_COMMIT = "479f2eef391516a6e5aedafc5783867b6b77ade9"
B12X_COMMIT = "2fcf23a0ce269be27b2e03fece73d46e90e6aeea"
SOURCE_BEFORE_SHA256 = "519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914"
SOURCE_AFTER_SHA256 = "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
PATCH_SHA256 = "0a3779388cc5d3e404249d74b7794f68332c05662ce01bfc61437818da4e8c6c"
WORKSPACE_SOURCE_BEFORE_SHA256 = (
    "ea8bdd2bd23f61811001a879623218f4a6c678f1e566946f1d6098d3e01f688d"
)
WORKSPACE_SOURCE_AFTER_SHA256 = (
    "85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf"
)
WORKSPACE_PATCH_SHA256 = (
    "dfdc9b9de8105ddb8ec5f380387fcee8559d667f3879932900aca44822c11103"
)
RUNTIME_PROFILE_SHA256 = (
    "ba37fd3df288bc29e6268bc94a29c872f08bd7c8a764b16e0419631efa6d4446"
)
MANIFEST = Path("/opt/glm53-cache-seqlens/source-manifest.json")
PATCH = Path("/usr/local/bin/patch-glm53-cache-seqlens")
WORKSPACE_PATCH = Path("/usr/local/bin/patch-glm53-profile-workspace")
RUNTIME_PROFILE = Path("/usr/local/bin/serve-glm53-official-fp8")
SOURCE = Path(
    "/opt/glm53-src/vllm/vllm/v1/attention/backends/mla/b12x_mla_sparse.py"
)
WORKSPACE_SOURCE = Path(
    "/opt/glm53-src/vllm/vllm/models/deepseek_v4/nvidia/b12x_indexer.py"
)

LABELS = {
    "io.github.devinkuhn.glm53.cache-seqlens.base-image-id": BASE_IMAGE_ID,
    "io.github.devinkuhn.glm53.cache-seqlens.contract": "request-rows-max-8",
    "io.github.devinkuhn.glm53.cache-seqlens.patch-sha256": PATCH_SHA256,
    "io.github.devinkuhn.glm53.cache-seqlens.source-before-sha256": SOURCE_BEFORE_SHA256,
    "io.github.devinkuhn.glm53.cache-seqlens.source-after-sha256": SOURCE_AFTER_SHA256,
    "io.github.devinkuhn.glm53.profile-workspace.contract": "no-full-logits-reservation",
    "io.github.devinkuhn.glm53.profile-workspace.patch-sha256": WORKSPACE_PATCH_SHA256,
    "io.github.devinkuhn.glm53.profile-workspace.source-before-sha256": (
        WORKSPACE_SOURCE_BEFORE_SHA256
    ),
    "io.github.devinkuhn.glm53.profile-workspace.source-after-sha256": (
        WORKSPACE_SOURCE_AFTER_SHA256
    ),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_labels(labels: Mapping[str, str]) -> None:
    for key, expected in LABELS.items():
        require(labels.get(key) == expected, f"label {key} mismatch")


def verify_manifest(path: Path) -> None:
    value = json.loads(path.read_text())
    require(value["architecture"] == "linux/amd64", "manifest architecture mismatch")
    require(value["base_image_id"] == BASE_IMAGE_ID, "overlay base image mismatch")
    require(value["sources"]["vllm_commit"] == VLLM_COMMIT, "vLLM commit mismatch")
    require(value["sources"]["b12x_commit"] == B12X_COMMIT, "B12X commit mismatch")
    patch = value["patch"]
    require(patch["sha256"] == PATCH_SHA256, "manifest patch hash mismatch")
    require(
        patch["source_before_sha256"] == SOURCE_BEFORE_SHA256,
        "manifest source-before hash mismatch",
    )
    require(
        patch["source_after_sha256"] == SOURCE_AFTER_SHA256,
        "manifest source-after hash mismatch",
    )
    workspace_patch = value["workspace_patch"]
    require(
        workspace_patch["sha256"] == WORKSPACE_PATCH_SHA256,
        "manifest workspace patch hash mismatch",
    )
    require(
        workspace_patch["source_before_sha256"] == WORKSPACE_SOURCE_BEFORE_SHA256,
        "manifest workspace source-before hash mismatch",
    )
    require(
        workspace_patch["source_after_sha256"] == WORKSPACE_SOURCE_AFTER_SHA256,
        "manifest workspace source-after hash mismatch",
    )
    require(
        value["runtime_profile"]["sha256"] == RUNTIME_PROFILE_SHA256,
        "runtime profile hash mismatch",
    )
    contract = value["contracts"]
    require(contract["max_model_len"] == 1048576, "exact 1M contract changed")
    require(contract["max_num_seqs"] == 8, "request capacity changed")
    require(
        contract["max_num_batched_tokens_exercised"] == [4096, 8192],
        "exercised token capacities changed",
    )
    require(contract["mtp_tokens"] == 3, "MTP3 changed")
    require(
        contract["dcp_profiles_exercised"] == [1, 4],
        "exercised DCP profiles changed",
    )
    require(contract["checkpoint"] == "official-fp8-unchanged", "checkpoint changed")
    qualification = value["qualification"]
    passed = qualification["live_passed"]
    require(passed["decode_context_parallel_size"] == 1, "DCP1 receipt changed")
    require(passed["max_num_batched_tokens"] == 4096, "batch4096 receipt changed")
    require(passed["requested_cudagraph_mode"] == "FULL", "requested graphs changed")
    require(
        passed["effective_cudagraph_mode"] == "FULL_DECODE_ONLY",
        "runtime graph downgrade changed",
    )
    unqualified = qualification["unqualified"]
    require(unqualified["decode_context_parallel_size"] == 4, "DCP4 status changed")
    require(unqualified["max_num_batched_tokens"] == 8192, "DCP4 batch changed")
    require("8 GiB workspace" in unqualified["reason"], "DCP4 failure missing")


def verify_source(path: Path) -> None:
    require(path.is_file(), f"missing patched source {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == SOURCE_AFTER_SHA256, f"{path} sha256 {actual}")
    text = path.read_text()
    for token in (
        "def _request_cache_seq_lens(",
        "max_seqs=self._max_seqs",
        "seq_lens[:num_reqs].contiguous()",
        "max_batch=self._max_seqs",
        "rows={num_reqs}, capacity={max_seqs}",
    ):
        require(token in text, f"request cache-seqlens contract missing: {token}")
    for forbidden in (
        "cache_seq_lens_per_token",
        "cache_seq_lens_per_token_buffer",
        "host_lens = np.zeros((num_tokens,)",
    ):
        require(forbidden not in text, f"token-shaped cache lengths remain: {forbidden}")


def verify_workspace_source(path: Path) -> None:
    require(path.is_file(), f"missing patched source {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == WORKSPACE_SOURCE_AFTER_SHA256, f"{path} sha256 {actual}")
    text = path.read_text()
    for token in (
        "def _reserve_profile_workspace(self, q: torch.Tensor)",
        "current_workspace_manager().get_simultaneous(*plan.shapes_and_dtypes())",
        "(max(self.max_model_len, 1), _INDEX_HEAD_DIM)",
        "workspace_k_rows=self.max_model_len",
    ):
        require(token in text, f"bounded profile workspace contract missing: {token}")
    require(
        "(max(q_rows, 1), max(self.max_model_len, 1))" not in text,
        "stale full-logits profile reservation remains",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--skip-labels", action="store_true")
    args = parser.parse_args()

    require(platform.machine() in ("x86_64", "amd64"), "runtime is not AMD64")
    require(
        hashlib.sha256(PATCH.read_bytes()).hexdigest() == PATCH_SHA256,
        "installed patch hash mismatch",
    )
    require(
        hashlib.sha256(WORKSPACE_PATCH.read_bytes()).hexdigest()
        == WORKSPACE_PATCH_SHA256,
        "installed workspace patch hash mismatch",
    )
    require(
        hashlib.sha256(RUNTIME_PROFILE.read_bytes()).hexdigest()
        == RUNTIME_PROFILE_SHA256,
        "installed runtime profile hash mismatch",
    )
    verify_manifest(args.manifest)
    verify_source(args.source)
    verify_workspace_source(WORKSPACE_SOURCE)
    installed = (
        Path(importlib.import_module("vllm").__file__).resolve().parent
        / "v1/attention/backends/mla/b12x_mla_sparse.py"
    )
    verify_source(installed)
    verify_workspace_source(
        Path(importlib.import_module("vllm").__file__).resolve().parent
        / "models/deepseek_v4/nvidia/b12x_indexer.py"
    )
    if not args.skip_labels:
        verify_labels(dict(item.split("=", 1) for item in args.label))
    print(
        "PASS static cache_seqlens=request-rows<=8 profile-workspace=bounded "
        "live-qualified=DCP1/MTP3/1M/batch4096/FULL_DECODE_ONLY "
        "DCP4/batch8192=unqualified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
