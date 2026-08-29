from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/lmcache-dcp-layout-overlay"
PAYLOAD = ROOT / "docker/glm53-flash/official-lmcache-port/payload/site-packages"
GEOMETRY = LANE / "dcp_layout.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"
SECRET_VERIFIER = LANE / "verify_no_secrets.py"
MANIFEST = (
    ROOT / "docker/glm53-flash/official-lmcache-port/source-manifest.json"
)
CONNECTOR = (
    PAYLOAD / "lmcache/integration/vllm/lmcache_mp_connector.py"
)
GROUP_EDITS = (
    PAYLOAD / "lmcache/integration/vllm/kv_cache_group_edits.py"
)
ADAPTER = (
    PAYLOAD / "lmcache/integration/vllm/vllm_multi_process_adapter.py"
)


@dataclass
class AttentionSpec:
    block_size: int


@dataclass
class FullAttentionSpec(AttentionSpec):
    pass


@dataclass
class MambaSpec:
    block_size: int
    mamba_cache_mode: str = "align"


@dataclass
class UniformTypeKVCacheSpecs:
    block_size: int
    kv_cache_specs: dict[str, object] = field(default_factory=dict)


def _load_geometry():
    spec = importlib.util.spec_from_file_location("glm53_dcp_layout", GEOMETRY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_connector_alignment_validator():
    """Resolve the validator that the final connector source binds at runtime."""
    tree = ast.parse(CONNECTOR.read_text())
    local_definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "validate_mamba_step_alignment"
    ]
    if not local_definitions:
        return _load_geometry().validate_mamba_step_alignment

    module = ast.Module(body=local_definitions, type_ignores=[])
    namespace = {"VllmConfig": object}
    exec(compile(ast.fix_missing_locations(module), str(CONNECTOR), "exec"), namespace)
    return namespace["validate_mamba_step_alignment"]


def _kv_config(attention: int = 2304, recurrent: int = 2304):
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=FullAttentionSpec(attention)),
            SimpleNamespace(kv_cache_spec=MambaSpec(recurrent)),
        ]
    )


def _config(
    *,
    dcp: int = 4,
    interleave: int = 4,
    cli_block: int = 256,
    max_batched: int = 8192,
    world_size: int = 4,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(model="org/glm-5.3-flash"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=interleave,
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            world_size=world_size,
        ),
        cache_config=SimpleNamespace(
            block_size=cli_block,
            mamba_cache_mode="align",
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
    )


def test_glm53_resolves_9216_attention_2304_recurrent_and_lcm():
    geometry = _load_geometry()
    config = _config()
    kv_config = _kv_config()

    assert geometry.get_group_tokens_per_block(config, kv_config) == [9216, 2304]
    assert geometry.get_lmcache_scheduler_block_size(config, kv_config) == 9216


def test_mamba_step_alignment_uses_resolved_2304_not_cli_256():
    geometry = _load_geometry()
    with pytest.raises(ValueError, match=r"block_size=2304"):
        geometry.validate_mamba_step_alignment(
            _config(max_batched=2048), _kv_config()
        )

    geometry.validate_mamba_step_alignment(_config(max_batched=2304), _kv_config())


def test_d10_connector_alignment_abi_uses_authoritative_resolved_geometry():
    validator = _load_connector_alignment_validator()

    with pytest.raises(ValueError, match=r"block_size=2304"):
        validator(_config(max_batched=2048), _kv_config())

    assert list(inspect.signature(validator).parameters) == [
        "vllm_config",
        "kv_cache_config",
    ]
    assert inspect.signature(validator).parameters["kv_cache_config"].default is None

    validator(_config(max_batched=256))
    validator(_config(max_batched=2304), _kv_config())


def test_dcp_interleave_namespaces_identity_and_inverse():
    geometry = _load_geometry()
    interleave4 = geometry.get_lmcache_model_name(_config(interleave=4))
    interleave8 = geometry.get_lmcache_model_name(_config(interleave=8))

    assert interleave4 != interleave8
    assert interleave4.endswith("##lmcache-dcp-layout-v1-d4-interleave4")
    assert geometry.get_lmcache_base_model_name(interleave4) == "org/glm-5.3-flash"


def test_dcp_disabled_or_interleave_one_preserves_legacy_identity():
    geometry = _load_geometry()
    assert geometry.get_lmcache_model_name(_config(dcp=1, interleave=4)) == (
        "org/glm-5.3-flash"
    )
    assert geometry.get_lmcache_model_name(_config(dcp=4, interleave=1)) == (
        "org/glm-5.3-flash"
    )
    assert geometry.get_lmcache_base_model_name("org/glm-5.3-flash") == (
        "org/glm-5.3-flash"
    )


def test_interleave_four_and_resolved_divisors_are_accepted():
    geometry = _load_geometry()
    geometry.validate_dcp_support(_config(interleave=4), 1, _kv_config())
    geometry.validate_dcp_support(_config(interleave=768), 1, _kv_config())


@pytest.mark.parametrize("interleave", [0, 2305, 1000])
def test_invalid_or_nondividing_interleave_is_rejected(interleave: int):
    geometry = _load_geometry()
    with pytest.raises(ValueError, match="interleave|evenly divide"):
        geometry.validate_dcp_support(
            _config(interleave=interleave), 1, _kv_config()
        )


def test_uniform_leaf_specs_scale_attention_but_not_recurrent():
    geometry = _load_geometry()
    wrapped_attention = UniformTypeKVCacheSpecs(
        2304, {"a": FullAttentionSpec(2304), "b": FullAttentionSpec(2304)}
    )
    wrapped_mamba = UniformTypeKVCacheSpecs(2304, {"m": MambaSpec(2304)})

    assert geometry.get_tokens_per_block(wrapped_attention, 4) == 9216
    assert geometry.get_tokens_per_block(wrapped_mamba, 4) == 2304


def _load_group_edits(monkeypatch: pytest.MonkeyPatch):
    class KVCacheSpecKind(Enum):
        FULL_ATTENTION = auto()
        SLIDING_WINDOW = auto()
        CHUNKED_LOCAL_ATTENTION = auto()
        SINK_FULL_ATTENTION = auto()
        CROSS_ATTENTION = auto()
        MAMBA = auto()
        MLA_ATTENTION = auto()

    kv_interface = ModuleType("vllm.v1.kv_cache_interface")
    kv_interface.KVCacheConfig = object
    kv_interface.KVCacheSpec = object
    kv_interface.KVCacheSpecKind = KVCacheSpecKind
    kv_interface.get_kv_cache_spec_kind = lambda spec: getattr(
        spec, "kind", KVCacheSpecKind.MAMBA
    )
    logging = ModuleType("lmcache.logging")
    logging.init_logger = lambda _name: SimpleNamespace(info=lambda *_a, **_k: None)
    utils = ModuleType("lmcache.v1.gpu_connector.utils")
    utils.LayoutHints = dict
    for name in (
        "vllm",
        "vllm.v1",
        "lmcache",
        "lmcache.v1",
        "lmcache.v1.gpu_connector",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", kv_interface)
    monkeypatch.setitem(sys.modules, "lmcache.logging", logging)
    monkeypatch.setitem(sys.modules, "lmcache.v1.gpu_connector.utils", utils)

    spec = importlib.util.spec_from_file_location("glm53_group_edits", GROUP_EDITS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("layout", "shape"),
    [("BLHNC", (3, 1, 4, 4)), ("BLNHC", (3, 4, 1, 4))],
)
def test_blocks_first_unified_views_preserve_pool_stride_and_pointer(
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    shape: tuple[int, ...],
):
    torch = pytest.importorskip("torch")
    edits = _load_group_edits(monkeypatch)
    pool = torch.arange(3 * 2 * 16, dtype=torch.float32)
    layer = pool.as_strided(
        (3, 1, 1, 13),
        (32, 13, 13, 1),
        storage_offset=16,
    )
    spec = SimpleNamespace(
        block_size=4,
        page_size_bytes=64,
        state_content_size_bytes=52,
    )

    edited = edits._MambaUnifiedViewEdit().apply(
        spec, layer, {"kv_layout": layout}
    )

    assert tuple(edited.shape) == shape
    assert edited.stride(0) == 32
    assert edited.data_ptr() == layer.data_ptr()


def test_four_rank_hybrid_ownership_remains_all_ranks_required():
    tree = ast.parse(ADAPTER.read_text())
    strategy = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ParallelStrategy"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="dataclasses",
                names=[ast.alias(name="dataclass")],
                level=0,
            ),
            strategy,
        ],
        type_ignores=[],
    )
    namespace: dict[str, object] = {}
    exec(compile(ast.fix_missing_locations(module), str(ADAPTER), "exec"), namespace)
    cls = namespace["ParallelStrategy"]
    ranks = [
        cls(False, 4, rank, 4, 1, 1)
        for rank in range(4)
    ]

    assert [rank.kv_world_size for rank in ranks] == [4, 4, 4, 4]
    assert [rank.kv_worker_id for rank in ranks] == [0, 1, 2, 3]
    assert [rank.kv_tp_size for rank in ranks] == [4, 4, 4, 4]
    assert all(rank.is_kv_writer for rank in ranks)
    assert "[key, self.tp_size]" in ADAPTER.read_text()


def test_connector_wires_resolved_geometry_to_both_adapters_and_logs_it():
    source = CONNECTOR.read_text()
    assert "get_lmcache_scheduler_block_size" in source
    assert source.count("vllm_block_size=scheduler_block_size") == 2
    assert source.count("model_name=cache_model_name") == 2
    assert "LMCache resolved KV group spans" in source


def test_thin_image_consolidates_phases_a_through_c5_in_one_layer():
    source = DOCKERFILE.read_text()
    assert (
        "ARG ROOTFS_BASE_IMAGE_ID="
        "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
    ) in source
    assert (
        "ARG PHASE_C_IMAGE_ID="
        "sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b"
    ) in source
    assert source.count("\nRUN ") == 1
    for contract in (
        "patch_vllm_truthful_graph_dispatch.py",
        "patch_vllm_gdn_metadata_arena.py",
        "patch_vllm_pooled_selector_graph.py",
        "dcp_layout.py",
        "lmcache_mp_connector.py",
        "kv_cache_group_edits.py",
        "official-lmcache-port/source-manifest.json",
        "verify-glm53-lmcache-dcp-layout",
        'io.github.devinkuhn.glm53.phase="C.5"',
        "io.github.devinkuhn.glm53.phase-c-source.digest",
        "io.github.devinkuhn.glm53.stable-source.digest",
        "io.github.devinkuhn.glm53.dispatch-invariant",
        "io.github.devinkuhn.glm53.gdn-metadata-arena",
        "io.github.devinkuhn.glm53.pooled-selector",
        "io.github.devinkuhn.glm53.lmcache-dcp-layout",
        "io.github.devinkuhn.glm53.source-manifest.sha256",
    ):
        assert contract in source


def test_manifest_records_phase_c5_sources_and_upstream_provenance():
    import json

    contract = json.loads(MANIFEST.read_text())["dcp_interleave_layout"]
    assert contract["upstream_pr"] == "LMCache/LMCache#4809"
    assert contract["version"] == 1
    assert contract["group_spans"] == {
        "attention_dcp4": 9216,
        "mamba_replicated": 2304,
        "scheduler_lcm": 9216,
    }
    assert contract["sources"] == {
        "lmcache/integration/vllm/dcp_layout.py": (
            "56999cd19717b88f1287a169d3448bdd46e07767417e55d3a392cb9e5e5d0944"
        ),
        "lmcache/integration/vllm/kv_cache_group_edits.py": (
            "26c03947652b1c85b3303f7dbaad6aa5f1d3ded1fa1988ac237805162c4d6d25"
        ),
        "lmcache/integration/vllm/lmcache_mp_connector.py": (
            "4a9a74a026542fde65d3962cbd7c9f26504d16fb3e0eae9385b8babb2c30384f"
        ),
    }


def test_build_verifies_phase_c_source_layer_limit_and_no_secrets():
    source = BUILD.read_text()
    assert (
        "sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b"
        in source
    )
    assert "actual Phase C source image mismatch" in source
    assert "(( image_layers <= 127 ))" in source
    assert "--network=none" in source
    assert "verify_no_secrets.py" in source
    assert "verify-glm53-lmcache-dcp-layout" in source
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
        "buildx",
    ):
        assert forbidden not in source


def test_runtime_verifier_covers_geometry_views_ownership_and_exact_imports():
    source = VERIFIER.read_text()
    for contract in (
        "9216",
        "2304",
        "get_lmcache_base_model_name",
        "validate_mamba_step_alignment",
        "connector_validate_mamba_step_alignment",
        "inspect.signature(connector_validate_mamba_step_alignment)",
        "validate_dcp_support",
        "BLHNC",
        "BLNHC",
        "data_ptr",
        "kv_world_size",
        "kv_worker_id",
        "is_kv_writer",
        "vllm_block_size=scheduler_block_size",
        "importlib.metadata.version",
        "Path(module.__file__).resolve()",
        "AttentionCGSupport.UNIFORM_BATCH",
    ):
        assert contract in source
    assert SECRET_VERIFIER.read_text().startswith("#!/usr/bin/env python3\n")
