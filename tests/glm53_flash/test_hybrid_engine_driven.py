from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/official-lmcache-port"
LMCACHE = LANE / "payload/site-packages/lmcache"
WORKER = LMCACHE / "v1/multiprocess/transfer_context/worker_transfer.py"
ASYNC = LMCACHE / "v1/multiprocess/transfer_context/async_engine_driven.py"
CUSTOM_TYPES = LMCACHE / "v1/multiprocess/custom_types.py"
SERVER = LMCACHE / "v1/multiprocess/modules/engine_driven_transfer.py"
SERVER_TRANSFER = LMCACHE / "v1/multiprocess/modules/server_transfer.py"
STORAGE_MANAGER = LMCACHE / "v1/distributed/storage_manager.py"
L1_MANAGER = LMCACHE / "v1/distributed/l1_manager.py"
BASE = LMCACHE / "v1/multiprocess/transfer_context/base.py"
PICKLE = LMCACHE / "v1/multiprocess/transfer_context/pickle.py"
SHM = LMCACHE / "v1/multiprocess/transfer_context/shm.py"
DOCKERFILE = LANE / "Dockerfile"
VERIFIER = LANE / "verify_image.py"
MANIFEST = LANE / "source-manifest.json"


def _function_source(path: Path, class_name: str, function_name: str) -> str:
    source = path.read_text()
    tree = ast.parse(source)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    fn = next(
        node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    )
    return ast.get_source_segment(source, fn) or ""


def test_registration_carries_stable_group_layout_descriptors():
    custom_types = CUSTOM_TYPES.read_text()
    for contract in (
        "class EngineDrivenGroupLayout",
        "engine_group_idx: int",
        "object_group_id: int",
        "layer_indices:",
        "blocks_per_chunk: int",
        "shape:",
        "dtype_str: str",
        "group_layouts:",
    ):
        assert contract in custom_types


def test_store_and_retrieve_are_group_aware_and_never_flatten_hybrid_ids():
    for path, class_name in (
        (WORKER, "EngineDrivenTransferContext"),
        (ASYNC, "AsyncEngineDrivenTransferContext"),
    ):
        store = _function_source(path, class_name, "submit_store")
        assert "_single_group_block_ids" not in store
        assert "_gather_group_payloads" in store

    retrieve = _function_source(
        WORKER, "EngineDrivenTransferContext", "submit_retrieve"
    )
    assert "_single_group_block_ids" not in retrieve
    assert "_scatter_group_payloads" in retrieve
    base = BASE.read_text()
    assert base.count("resolve_block_stride_and_log_layout(") >= 2
    assert base.count("block_stride_elems=block_stride_elems") >= 2


def test_server_reserves_and_retrieves_every_object_group_fail_closed():
    server = SERVER.read_text()
    strategy = SERVER_TRANSFER.read_text()
    assert "_resolve_group_obj_keys" in server
    assert "_resolve_single_group_obj_keys" not in server
    assert "group_layout_descs" in server
    assert "group_chunk_indices" in strategy
    assert "len(group_payloads) != len(group_obj_keys)" in strategy
    assert "all groups" in strategy.lower()
    assert "abort_write" in strategy
    assert "def abort_write" in STORAGE_MANAGER.read_text()
    assert "def abort_write" in L1_MANAGER.read_text()


def test_failed_shm_gathers_abort_reservations_and_drain_async_copies():
    worker_store = _function_source(
        WORKER, "EngineDrivenTransferContext", "submit_store"
    )
    async_store = _function_source(
        ASYNC, "AsyncEngineDrivenTransferContext", "submit_store"
    )
    shm_abort = _function_source(SHM, "EngineDrivenContextShm", "abort_store")
    server_commit = _function_source(
        SERVER_TRANSFER, "ShmTransferStrategy", "commit_store"
    )
    assert "abort_store" in worker_store
    assert "_copy_stream.synchronize()" in async_store
    assert "abort_store" in async_store
    assert "ENGINE_DRIVEN_ABORT_STORE_PAYLOAD" in shm_abort
    assert "abort_write" in server_commit


def test_pickle_retrieve_validates_group_wire_shape_and_legacy_single_group():
    prepare = _function_source(
        PICKLE, "EngineDrivenContextPickle", "prepare_retrieve"
    )
    assert "isinstance(chunks[0], torch.Tensor)" in prepare
    assert "len(chunks) != len(layouts)" in prepare
    assert "chunk.dtype != dtype" in prepare
    assert "tuple(chunk.shape) != tuple(layout.shape)" in prepare


def test_thin_image_installs_both_protocol_ends_and_native_hybrid_verifier():
    dockerfile = DOCKERFILE.read_text()
    for relative in (
        "v1/multiprocess/custom_types.py",
        "v1/multiprocess/transfer_context/base.py",
        "v1/multiprocess/transfer_context/worker_transfer.py",
        "v1/multiprocess/transfer_context/async_engine_driven.py",
        "v1/multiprocess/transfer_context/pickle.py",
        "v1/multiprocess/transfer_context/shm.py",
        "v1/multiprocess/modules/engine_driven_transfer.py",
        "v1/multiprocess/modules/server_transfer.py",
        "v1/distributed/storage_manager.py",
        "v1/distributed/l1_manager.py",
    ):
        assert f"COPY payload/site-packages/lmcache/{relative} " in dockerfile

    verifier = VERIFIER.read_text()
    for contract in (
        "verify_hybrid_engine_driven_round_trip",
        "15_510_528",
        "(12, 11, 11, 12)",
        "(561, 561, 561, 528)",
        "torch.int8",
        "torch.uint8",
        "padding canary",
        "first block",
        "final block",
        "for tp_rank in range(4)",
    ):
        assert contract in verifier


def test_hybrid_protocol_overlays_are_hash_pinned():
    manifest = json.loads(MANIFEST.read_text())["engine_driven_hybrid_groups"]
    assert "all registered object groups" in manifest["atomicity"]
    for relative, expected in manifest["sources"].items():
        source = LMCACHE / relative.removeprefix("lmcache/")
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        assert expected in VERIFIER.read_text()
