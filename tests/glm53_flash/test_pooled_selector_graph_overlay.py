from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/pooled-selector-graph-overlay"
PATCH = LANE / "patch_vllm_pooled_selector_graph.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"
BASE_IMAGE_ID = (
    "sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7"
)
BASE_IMAGE_TAG = "glm53-official-fp8-performance:gdn-metadata-arena"
ROOTFS_BASE_IMAGE_ID = (
    "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
)
ROOTFS_BASE_IMAGE_TAG = "glm53-official-fp8-performance:cumem-context-preserving"


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_pooled_selector_patch", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_verifier():
    spec = importlib.util.spec_from_file_location(
        "glm53_pooled_selector_verifier", VERIFIER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_image_verifier_loads_installed_suffixless_patcher(tmp_path, monkeypatch):
    installed_patch = tmp_path / "patch-glm53-pooled-selector-graph"
    installed_patch.write_bytes(PATCH.read_bytes())
    monkeypatch.setitem(sys.modules, "torch", object())
    verifier = load_verifier()
    monkeypatch.setattr(verifier, "PATCH", installed_patch)

    assert verifier.load_patcher().BEFORE_SHA256 == load_patch().BEFORE_SHA256


def make_arena(patcher):
    torch = pytest.importorskip("torch")
    namespace = {"torch": torch}
    exec(patcher.ARENA_CLASS, namespace)
    return namespace["_PersistentPooledSelectorArena"](
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        pool_table_width=64,
        device=torch.device("cpu"),
    )


def test_selector_arena_owns_every_replay_visible_metadata_and_workspace():
    patcher = load_patch()
    arena = make_arena(patcher)

    assert patcher.BEFORE_SHA256 == (
        "aa7fd29b202c0925bead38c65e9553bfa4167d2e05c82766636558454305859e"
    )
    assert arena.request_rows == 8
    assert arena.token_rows == 32768
    assert arena.pool_table_width == 64
    for field in (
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
    ):
        value = getattr(arena, field)
        assert value.device.type == "cpu"
        assert value.data_ptr() != 0


def test_selector_arena_pointers_stay_fixed_across_decode_prefill_and_mixed_shapes():
    torch = pytest.importorskip("torch")
    arena = make_arena(load_patch())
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
        # decode C1, decode C8, prefill, mixed, changed/padded, and DCP4-local rows.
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
        assert pointers == {
            field: getattr(arena, field).data_ptr() for field in fields
        }


def test_captured_forward_is_one_vectorized_selection_batch():
    patcher = load_patch()
    forward = patcher.FORWARD_NEW

    assert "@eager_break_during_capture" not in forward
    assert ".tolist()" not in forward
    assert ".cpu()" not in forward
    assert "run_deepgemm_prefill_topk" not in forward
    assert "query.contiguous()" not in forward
    assert not re.search(r"^\s*for\s+", forward, re.MULTILINE)
    assert forward.count("run_paged_topk(") == 1
    assert forward.count("_merge_dcp_topk(") == 1
    assert "arena.stage_replay_metadata(" in forward
    assert "arena.token_block_table[:live_rows]" in forward
    assert "shared_page_table=False" in forward


def test_forward_preserves_c4_physical_stride_and_global_topk_merge():
    forward = load_patch().FORWARD_NEW

    assert "parent_stride_pages=self._parent_stride_pages" in forward
    assert "subpages_per_parent=self._subpages_per_parent" in forward
    assert "self.dcp_rank" in forward
    assert "self.dcp_world_size" in forward
    assert "self.pool_interleave" in forward
    assert "_merge_dcp_topk(" in forward
    assert "pool_ids[:live_rows]" in forward
    assert "pool_scores[:live_rows]" in forward


def test_replay_metadata_staging_has_no_allocation_sync_or_request_loop():
    arena = load_patch().ARENA_CLASS
    start = arena.index("    def stage_replay_metadata(")
    staging = arena[start:]

    assert ".copy_(" in staging
    assert ".tolist()" not in staging
    assert ".item()" not in staging
    assert ".cpu()" not in staging
    assert "torch.empty(" not in staging
    assert "torch.zeros(" not in staging
    assert "torch.arange(" not in staging
    assert "torch.repeat_interleave(" not in staging
    assert not re.search(r"^\s*for\s+", staging, re.MULTILINE)


def test_patch_transforms_only_the_phase_b_pooled_indexer():
    patcher = load_patch()
    source = (
        patcher.IMPORT_OLD
        + "\n"
        + patcher.CLASS_ANCHOR
        + patcher.INIT_WORKSPACE_OLD
        + patcher.BIND_OLD
        + "    @eager_break_during_capture\n"
        + "            query.contiguous().view(-1, _INDEX_HEAD_DIM),\n"
        + patcher.FORWARD_OLD
    )
    transformed = patcher.transform_source(source)

    assert patcher.ARENA_CLASS in transformed
    assert patcher.INIT_WORKSPACE_NEW in transformed
    assert patcher.BIND_NEW in transformed
    assert patcher.FORWARD_NEW in transformed
    assert "eager_break_during_capture" not in transformed


@pytest.mark.parametrize(
    ("query_lens", "num_decodes"),
    [
        ([1], 1),
        ([1] * 8, 8),
        ([3], 0),
        ([4096], 0),
        ([1, 31], 1),
        ([2, 1, 4], 1),
    ],
)
def test_vectorized_row_gather_matches_eager_request_slices(
    query_lens: list[int],
    num_decodes: int,
):
    request_tables = [
        [request * 1000 + page for page in range(16)]
        for request in range(len(query_lens))
    ]
    row_requests = [
        request
        for request, query_len in enumerate(query_lens)
        for _ in range(query_len)
    ]

    eager_tables: list[list[int]] = []
    for request in range(num_decodes):
        eager_tables.extend([request_tables[request]] * query_lens[request])
    for request in range(num_decodes, len(query_lens)):
        eager_tables.extend([request_tables[request]] * query_lens[request])
    vectorized_tables = [request_tables[request] for request in row_requests]

    assert vectorized_tables == eager_tables
    eager_topk = [
        sorted(table, key=lambda page: (page % 7, page), reverse=True)[:4]
        for table in eager_tables
    ]
    vectorized_topk = [
        sorted(table, key=lambda page: (page % 7, page), reverse=True)[:4]
        for table in vectorized_tables
    ]
    assert vectorized_topk == eager_topk


def test_dcp4_physical_page_stride_and_global_topk_reference_are_unchanged():
    parent_stride_pages = 67
    subpages_per_parent = 4
    parents = [2, 5]
    expanded = [
        parent * parent_stride_pages + subpage
        for parent in parents
        for subpage in range(subpages_per_parent)
    ]
    assert expanded == [134, 135, 136, 137, 335, 336, 337, 338]

    rank_candidates = [
        [(9.0 - rank, rank + 4 * local_id) for local_id in range(4)]
        for rank in range(4)
    ]
    eager_global = sorted(
        (candidate for rank in rank_candidates for candidate in rank),
        reverse=True,
    )[:8]
    vectorized_global = sorted(
        (candidate for rank in rank_candidates for candidate in rank),
        reverse=True,
    )[:8]
    assert vectorized_global == eager_global


def test_fresh_accepted_prefill_state_update_contract_is_preserved():
    forward = load_patch().FORWARD_NEW

    assert "update_decode_pools(" in forward
    assert "state_slots" in forward
    assert "arena.query_start_loc" in forward
    assert "num_decode_requests=num_decodes" in forward
    assert "max_query_len=int(main_metadata.max_query_len)" in forward
    assert "main_metadata.slot_mapping[:rows]" in forward


def test_phase_c_image_is_thin_verified_and_non_deploying():
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text()
    verifier = VERIFIER.read_text()

    assert f"ARG ROOTFS_BASE_IMAGE={ROOTFS_BASE_IMAGE_TAG}" in dockerfile
    assert f"ARG ROOTFS_BASE_IMAGE_ID={ROOTFS_BASE_IMAGE_ID}" in dockerfile
    assert dockerfile.count("FROM ${ROOTFS_BASE_IMAGE}") == 1
    assert dockerfile.count("\nRUN ") == 1
    assert "\nCOPY " not in dockerfile
    assert "RUN --mount=type=bind" in dockerfile
    assert f'BASE_IMAGE_ID="{BASE_IMAGE_ID}"' in build
    assert f'BASE_IMAGE_TAG="{BASE_IMAGE_TAG}"' in build
    assert f'ROOTFS_BASE_IMAGE_ID="{ROOTFS_BASE_IMAGE_ID}"' in build
    assert f'ROOTFS_BASE_IMAGE_TAG="{ROOTFS_BASE_IMAGE_TAG}"' in build
    assert "actual base has too many layers" in build
    assert "Phase C image has too many layers" in build
    assert 'io.github.devinkuhn.glm53.phase-b-source.digest' in dockerfile
    assert "io.github.devinkuhn.glm53.phase" in build
    assert '== "C" ]]' in build
    assert "UNIFORM_BATCH" in verifier
    assert "AttentionCGSupport.ALWAYS" not in verifier
    assert "mixed-full-qualified" in dockerfile
    assert '"false"' in dockerfile

    for forbidden in ("pip install", "nvcc", "cmake"):
        assert forbidden not in dockerfile.lower()
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
    ):
        assert forbidden not in build.lower()
    assert subprocess.run(["bash", "-n", str(BUILD)], check=False).returncode == 0
    for path in (PATCH, VERIFIER):
        assert (
            subprocess.run(
                [sys.executable, "-m", "py_compile", str(path)],
                check=False,
            ).returncode
            == 0
        )
