from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/official-lmcache-port"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
MANIFEST = LANE / "source-manifest.json"
VERIFIER = LANE / "verify_image.py"
README = LANE / "README.md"
CONNECTOR_EDIT = (
    LANE
    / "payload/site-packages/lmcache/integration/vllm/kv_cache_group_edits.py"
)
VLLM_KV_INTERFACE = (
    LANE / "payload/site-packages/vllm/v1/kv_cache_interface.py"
)
PADDED_PACKED_PATCH = LANE / "patch_lmcache_padded_packed_stride.py"
SLOT_STRIDE_PATCH = LANE / "patch_lmcache_slot_stride.py"

BASE_IMAGE_ID = (
    "sha256:1e131a3c0f3347ca24286cd24a3a14f8117faed63bebec3c3fe50af682841c91"
)
DONOR_IMAGE_ID = (
    "sha256:75870ba0b54f80886bd8f9eb3db6497875a82c0a511a83f81382ce9a82af7de8"
)


OTEL_EXPORTER_VERSION = "0.65b0"
OTEL_EXPORTER_WHEEL_SHA256 = (
    "3b3d24b586d0ad9712c7b52b7d19c8a9dfbb318b9b284121b5f95e90ed019367"
)
CONSOLE_SCRIPTS = {
    "lmcache": "from lmcache.cli.main import main",
    "lmcache_controller": "from lmcache.v1.api_server.__main__ import main",
    "lmcache_server": "from lmcache.v1.server.__main__ import main",
}
VENV_SHEBANG = "#!/opt/glm53-venv/bin/python\n"

CUPY_DISTRIBUTION = "cupy-cuda13x"
CUPY_VERSION = "14.0.1"
CUPY_DIST_INFO = f"cupy_cuda13x-{CUPY_VERSION}.dist-info"
CUPY_PACKAGES = ("cupy", "cupy_backends", "cupyx")
CUPY_RECORD_SHA256 = (
    "6355efcea20303e5f73bb42c88e7bf9a42071d7210aa3e0cb023611840a240f5"
)
CUPY_TREE_SHA256 = (
    "a48ea05a635a065ade9aa90ed01397b3b7c19957de0caa23470fcc6fdc82e081"
)
CUPY_FILE_COUNT = 2429
DONOR_SITE_PACKAGES = "/usr/local/lib/python3.12/dist-packages"
VENV_SITE_PACKAGES = "/opt/glm53-venv/lib/python3.12/site-packages"


def test_manifest_pins_exact_local_images_and_lmcache_payload():
    value = json.loads(MANIFEST.read_text())
    assert value["architecture"] == "linux/amd64"
    assert value["base_image_id"] == BASE_IMAGE_ID
    assert value["donor_image_id"] == DONOR_IMAGE_ID
    assert value["lmcache"]["version"] == "0.5.4"
    assert value["lmcache"]["path"] == "payload/site-packages/lmcache"
    assert value["lmcache"]["dist_info"] == (
        "payload/site-packages/lmcache-0.5.4.dist-info"
    )
    assert set(value["lmcache"]["native_extensions"]) == {
        "cuda_ops.cpython-312-x86_64-linux-gnu.so",
        "lmcache_fs.cpython-312-x86_64-linux-gnu.so",
        "lmcache_native.cpython-312-x86_64-linux-gnu.so",
        "lmcache_redis.cpython-312-x86_64-linux-gnu.so",
    }
    assert value["vllm_python_overlays"] == []
    port = value["mamba_connector_view"]
    assert port["source"] == CONNECTOR_EDIT.relative_to(LANE).as_posix()
    assert port["source_sha256"] == hashlib.sha256(
        CONNECTOR_EDIT.read_bytes()
    ).hexdigest()
    assert port["model_runtime_sha256"] == (
        "9f4810a898f2c704382d431f75b67edb3bbb333375c1d3d09c85cbcf2adc1c43"
    )
    assert port["model_workspace_sha256"] == (
        "72acc5ae3f61f7ecbebdb3a3a16b7c69c064d6fd7af23a1fcc3cf946bdaee952"
    )
    trace = value["allocation_trace"]
    assert set(trace) == {
        "vllm/v1/kv_cache_interface.py",
        "vllm/v1/core/kv_cache_utils.py",
        "vllm/v1/worker/utils.py",
        "vllm/v1/worker/gpu/attn_utils.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu_model_runner.py",
        "vllm/v1/attention/backends/mamba_attn.py",
        "vllm/model_executor/layers/mamba/abstract.py",
        "vllm/models/glm5next/nvidia/model.py",
    }
    assert all(
        set(hashes) == {"custom_sha256", "donor_sha256"}
        and all(len(digest) == 64 for digest in hashes.values())
        for hashes in trace.values()
    )
    padded = value["padded_packed_stride"]
    assert padded["format"] == "NL_X_NB_NH_BS_CS"
    assert padded["format_id"] == 12
    assert padded["patch"] == PADDED_PACKED_PATCH.name
    assert padded["patch_sha256"] == hashlib.sha256(
        PADDED_PACKED_PATCH.read_bytes()
    ).hexdigest()
    assert padded["runtime_before_sha256"] == (
        "659fd0f7c980e405ec6086004c8e912b4371577b4089bbc25610fe23fcfcba5b"
    )
    assert len(padded["runtime_after_sha256"]) == 64
    native_patch = LANE / padded["cuda_ops_patch"]
    native_binary = (
        LANE
        / "payload/site-packages/lmcache/cuda_ops.cpython-312-x86_64-linux-gnu.so"
    )
    assert padded["cuda_ops_source_commit"] == (
        "3e11b8ed191631e6f098b8038235823f1a410b24"
    )
    assert padded["cuda_ops_patch_sha256"] == hashlib.sha256(
        native_patch.read_bytes()
    ).hexdigest()
    slot_patch = LANE / padded["slot_runtime_patch"]
    native_slot_patch = LANE / padded["cuda_ops_slot_stride_patch"]
    assert slot_patch == SLOT_STRIDE_PATCH
    assert padded["slot_runtime_patch_sha256"] == hashlib.sha256(
        slot_patch.read_bytes()
    ).hexdigest()
    assert padded["cuda_ops_slot_stride_patch_sha256"] == hashlib.sha256(
        native_slot_patch.read_bytes()
    ).hexdigest()
    assert set(padded["slot_runtime_sources"]) == {
        "lmcache/v1/gpu_connector/gpu_connectors.py",
        "lmcache/v1/platform/torch_ops.py",
    }
    assert padded["cuda_ops_after_sha256"] == hashlib.sha256(
        native_binary.read_bytes()
    ).hexdigest()


def test_thin_image_copies_only_python_and_preserves_custom_extensions():
    text = DOCKERFILE.read_text()
    assert f"ARG BASE_IMAGE_ID={BASE_IMAGE_ID}" in text
    assert "FROM ${BASE_IMAGE}" in text
    assert "FROM ${BASE_IMAGE}\nARG BASE_IMAGE_ID" in text
    assert "patch_vllm_mamba_unified.py" not in text
    assert "kv_cache_group_edits.py" in text
    assert "COPY --chmod=0555 patch_lmcache_padded_packed_stride.py" in text
    assert "COPY --chmod=0555 patch_lmcache_slot_stride.py" in text
    assert (
        "COPY payload/site-packages/lmcache/"
        "cuda_ops.cpython-312-x86_64-linux-gnu.so "
        in text
    )
    assert "COPY payload/site-packages/ " not in text
    assert "/opt/glm53-venv/lib/python3.12/site-packages" in text
    assert "pip install" not in text
    assert "nvcc" not in text
    assert "cmake" not in text
    native_extensions = [
        path.relative_to(LANE).as_posix()
        for path in (LANE / "payload").rglob("*.so")
    ]
    assert native_extensions
    assert all(
        path.startswith("payload/site-packages/lmcache/") for path in native_extensions
    )
    assert not any(
        path.startswith(
            (
                "payload/site-packages/vllm/",
                "payload/site-packages/torch/",
                "payload/site-packages/b12x/",
            )
        )
        for path in native_extensions
    )


def test_verifier_covers_official_lmcache_hma_layout_and_mamba_geometry():
    text = VERIFIER.read_text()
    for contract in (
        '"lmcache": "0.5.4"',
        "SupportsHMA",
        "LMCacheMPConnector",
        "get_kv_cache_layout",
        "MambaSpec",
        "real_page_size_bytes",
        "543_195_136",
        "apply_kv_cache_group_edits",
        "create_kv_cache_views",
        "padded_page_size",
        "prefill_state_indices",
        "for tp_rank in range(4)",
        "model-facing Mamba view changed",
        "connector mutated the model-facing Mamba view",
        "KVCacheLayout",
        "b12x_indexer",
        "lmcache_fs",
        "_C_stable_libtorch.abi3.so",
        '["vllm", "--help"]',
        "NL_X_NB_NH_BS_CS",
        "15_510_528",
        "14_217_984",
        "verify_padded_packed_stride",
        "multi_layer_block_kv_transfer",
        "multi_layer_kv_transfer",
        "block_stride_elems=block_stride",
        "slot-transfer format-12 store",
        "slot-transfer format-12 retrieve",
        "padding changed during",
    ):
        assert contract in text


def test_padded_packed_patch_is_hash_gated_and_changes_only_stride_contract(
    tmp_path,
):
    spec = importlib.util.spec_from_file_location(
        "padded_packed_patch", PADDED_PACKED_PATCH
    )
    assert spec is not None and spec.loader is not None
    patcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patcher)

    source = (
        LANE
        / "payload/site-packages/lmcache/v1/gpu_connector/utils.py"
    ).read_text()
    target = tmp_path / patcher.RELATIVE
    target.parent.mkdir(parents=True)
    target.write_text(source)

    assert hashlib.sha256(target.read_bytes()).hexdigest() == (
        "659fd0f7c980e405ec6086004c8e912b4371577b4089bbc25610fe23fcfcba5b"
    )
    after = patcher.patch(tmp_path)
    assert after == patcher.EXPECTED_AFTER
    patched = target.read_text()
    assert "EngineKVFormat.NL_X_NB_NH_BS_CS," in patched
    assert "only NL_X_NB_BS_HS and " in patched
    assert '"NL_X_NB_NH_BS_CS are)' in patched
    assert patcher.patch(tmp_path) == after


def test_slot_stride_patch_is_hash_gated_and_forwards_to_all_calls(tmp_path):
    spec = importlib.util.spec_from_file_location("slot_stride_patch", SLOT_STRIDE_PATCH)
    assert spec is not None and spec.loader is not None
    patcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patcher)

    for relative in (patcher.CONNECTORS, patcher.TORCH_OPS):
        source = LANE / "payload/site-packages" / relative
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())

    after = patcher.patch(tmp_path)
    assert after == patcher.EXPECTED_AFTER
    connectors = (tmp_path / patcher.CONNECTORS).read_text()
    torch_ops = (tmp_path / patcher.TORCH_OPS).read_text()
    assert connectors.count("block_stride_elems=self.block_stride_elems") == 6
    assert connectors.count("resolve_block_stride_and_log_layout(") == 2
    assert "block_stride_elems: int = 0" in torch_ops
    assert patcher.patch(tmp_path) == after


def test_native_slot_stride_patch_uses_physical_block_steps():
    patch = (LANE / "lmcache_cuda_ops_slot_stride.patch").read_text()
    for contract in (
        "block_stride_elems",
        "block_stride_xwords",
        "block_idx * block_step",
        "py::arg(\"block_stride_elems\")",
    ):
        assert contract in patch


def _exported_names(path: Path) -> set[str]:
    return {
        node.name
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    }


def test_overlays_preserve_custom_exports_and_add_only_lmcache_contracts():
    kv_path = LANE / "payload/site-packages/vllm/v1/kv_cache_interface.py"
    kv_interface = kv_path.read_text()
    utils_path = LANE / "payload/site-packages/vllm/v1/attention/backends/utils.py"
    utils = utils_path.read_text()
    custom_exports = {
        "AttentionSpec",
        "ChunkedLocalAttentionSpec",
        "CrossAttentionSpec",
        "EncoderOnlyAttentionSpec",
        "FullAttentionSpec",
        "HiddenStateCacheSpec",
        "KVCacheConfig",
        "KVCacheGroupSpec",
        "KVCacheSpec",
        "KVCacheSpecKind",
        "KVCacheTensor",
        "KVQuantMode",
        "MLAAttentionSpec",
        "MambaSpec",
        "RSWASpec",
        "SinkFullAttentionSpec",
        "SlidingWindowMLASpec",
        "SlidingWindowSpec",
        "UniformTypeKVCacheSpecs",
        "get_kv_cache_spec_kind",
        "get_kv_cache_spec_sliding_window",
        "get_kv_quant_mode",
        "is_quantized_kv_cache",
        "kv_cache_uses_per_token_head_scales",
        "replace_as",
    }
    custom_utils_exports = {
        "KVSharingFastPrefillMetadata",
        "PerLayerParameters",
        "compute_causal_conv1d_metadata",
        "compute_mm_prefix_range_tensor",
        "create_fast_prefill_custom_backend",
        "fill_mm_prefix_query_ranges",
        "get_dcp_local_seq_lens",
        "get_flashinfer_layout_string",
        "get_num_attention_heads_from_layers",
        "get_per_layer_parameters",
        "get_supported_kv_cache_layouts",
        "infer_global_hyperparameters",
        "log2_lse_to_ln",
        "make_kv_sharing_fast_prefill_common_attn_metadata",
        "make_local_attention_virtual_batches",
        "mamba_get_block_table_tensor",
        "record_kv_cache_layout",
        "reorder_batch_to_split_decodes_and_prefills",
        "reshape_attn_output_for_spec_decode",
        "reshape_query_for_spec_decode",
        "resolve_kv_cache_layout",
        "split_decodes_and_prefills",
        "split_decodes_prefills_and_extends",
        "split_prefill_chunks",
        "subclass_attention_metadata",
    }
    assert custom_exports <= _exported_names(kv_path)
    assert custom_utils_exports <= _exported_names(utils_path)
    assert "from vllm.v1.kv_cache_layout import" in kv_interface
    assert "KVCacheLayout" in kv_interface
    assert "num_prefill_checkpoint_blocks" in kv_interface
    assert "tokens_per_state" in kv_interface
    assert "def real_page_size_bytes" in kv_interface
    assert "def get_kv_cache_layout" in utils


def test_model_facing_mamba_source_is_pristine_and_connector_owns_padded_view():
    assert hashlib.sha256(VLLM_KV_INTERFACE.read_bytes()).hexdigest() == (
        "9f4810a898f2c704382d431f75b67edb3bbb333375c1d3d09c85cbcf2adc1c43"
    )
    source = CONNECTOR_EDIT.read_text()
    assert "as_strided(" in source
    assert "storage_offset()" in source
    assert "untyped_storage().nbytes()" in source
    assert "spec.page_size_bytes" in source
    assert "physical_page_stride" in source
    assert "last_content_offset" in source


def test_build_is_native_fail_closed_and_has_no_external_mutation():
    text = BUILD.read_text().lower()
    assert '[[ "$(uname -m)" == x86_64 ]]' in text
    assert BASE_IMAGE_ID in text
    assert "docker build \\" in text
    assert "verify-glm53-official-lmcache-port" in text
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
        "buildx",
    ):
        assert forbidden not in text


def test_payload_ships_prometheus_exporter_matched_to_protected_otel():
    dist_info = (
        LANE
        / f"payload/site-packages/opentelemetry_exporter_prometheus-{OTEL_EXPORTER_VERSION}.dist-info"
    )
    package = LANE / "payload/site-packages/opentelemetry/exporter/prometheus"
    assert (package / "__init__.py").is_file()
    assert (package / "_mapping.py").is_file()
    assert f'__version__ = "{OTEL_EXPORTER_VERSION}"' in (
        package / "version/__init__.py"
    ).read_text()
    assert "class PrometheusMetricReader" in (package / "__init__.py").read_text()

    metadata = (dist_info / "METADATA").read_text()
    assert f"Version: {OTEL_EXPORTER_VERSION}" in metadata
    assert "Requires-Dist: opentelemetry-sdk~=1.44.0" in metadata
    assert "Requires-Dist: opentelemetry-sdk~=1.40.0" not in metadata

    # opentelemetry and opentelemetry.exporter are implicit namespace packages;
    # shipping an __init__.py would shadow the protected OTel 1.44.0 install.
    namespace_root = LANE / "payload/site-packages/opentelemetry"
    assert not (namespace_root / "__init__.py").exists()
    assert not (namespace_root / "exporter/__init__.py").exists()


def test_prometheus_exporter_payload_matches_its_own_wheel_record():
    dist_info = (
        LANE
        / f"payload/site-packages/opentelemetry_exporter_prometheus-{OTEL_EXPORTER_VERSION}.dist-info"
    )
    site_packages = LANE / "payload/site-packages"
    checked = 0
    for line in (dist_info / "RECORD").read_text().splitlines():
        name, digest, size = line.split(",")
        if not digest:
            continue
        payload = (site_packages / name).read_bytes()
        expected = digest.split("=", 1)[1]
        actual = (
            base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
            .rstrip(b"=")
            .decode()
        )
        assert actual == expected, name
        assert len(payload) == int(size), name
        checked += 1
    assert checked >= 10


def test_payload_installs_the_console_scripts_lmcache_dist_info_declares():
    entry_points = (
        LANE / "payload/site-packages/lmcache-0.5.4.dist-info/entry_points.txt"
    ).read_text()
    for name, import_line in CONSOLE_SCRIPTS.items():
        script = LANE / f"payload/bin/{name}"
        text = script.read_text()
        assert text.startswith(VENV_SHEBANG), name
        assert import_line in text, name
        assert "sys.exit(main())" in text, name
        # The venv interpreter, not the donor's system python3, must run these.
        assert "#!/usr/bin/python3" not in text, name
        assert f"{name} = " in entry_points, name


def test_dockerfile_inherits_exporter_and_console_scripts_from_derivative():
    text = DOCKERFILE.read_text()
    assert f"ARG BASE_IMAGE_ID={BASE_IMAGE_ID}" in text
    assert "COPY payload/bin/" not in text
    assert "pip install" not in text
    assert (
        f'io.github.devinkuhn.glm53.official-lmcache.otel-prometheus-exporter="{OTEL_EXPORTER_VERSION}"'
        in text
    )


def test_verifier_covers_prometheus_exporter_and_lmcache_console_entrypoint():
    text = VERIFIER.read_text()
    for contract in (
        '"opentelemetry-exporter-prometheus": "0.65b0"',
        "PrometheusMetricReader",
        "lmcache.cli.main",
        '["lmcache", "--help"]',
        '["lmcache_server"]',
        "lmcache_server <host> <port> <storage>",
        "CONSOLE_SCRIPTS",
        "Requirement",
        "init_otel_metrics",
    ):
        assert contract in text


def test_manifest_records_exporter_provenance_and_console_scripts():
    value = json.loads(MANIFEST.read_text())
    exporter = value["otel_prometheus_exporter"]
    assert exporter["version"] == OTEL_EXPORTER_VERSION
    assert exporter["wheel_sha256"] == OTEL_EXPORTER_WHEEL_SHA256
    assert exporter["donor_image_id"] != DONOR_IMAGE_ID
    assert exporter["rejected_donor_version"] == "0.61b0"
    assert "opentelemetry-sdk~=1.40.0" in exporter["rejection_reason"]
    assert exporter["path"] == "payload/site-packages/opentelemetry/exporter/prometheus"
    assert exporter["dist_info"] == (
        f"payload/site-packages/opentelemetry_exporter_prometheus-{OTEL_EXPORTER_VERSION}.dist-info"
    )
    assert value["console_scripts"] == sorted(CONSOLE_SCRIPTS)


def test_dockerfile_copies_the_exact_donor_cupy_build_into_the_venv():
    text = DOCKERFILE.read_text()
    assert f"ARG DONOR_IMAGE_ID={DONOR_IMAGE_ID}" in text
    assert "FROM ${DONOR_IMAGE} AS cupy-donor" in text
    for name in (*CUPY_PACKAGES, CUPY_DIST_INFO):
        assert (
            f"COPY --from=cupy-donor {DONOR_SITE_PACKAGES}/{name} "
            f"{VENV_SITE_PACKAGES}/{name}" in text
        ), name
    assert f'io.github.devinkuhn.glm53.cupy.version="{CUPY_VERSION}"' in text
    assert f'io.github.devinkuhn.glm53.cupy.record-sha256="{CUPY_RECORD_SHA256}"' in text
    # CuPy must arrive from the pinned donor image, never from an index.
    assert "pip install" not in text


def test_cupy_is_referenced_from_the_donor_image_not_committed_to_payload():
    payload = LANE / "payload/site-packages"
    for name in (*CUPY_PACKAGES, CUPY_DIST_INFO):
        assert not (payload / name).exists(), name


def test_build_pins_the_cupy_donor_image_by_id():
    text = BUILD.read_text()
    assert DONOR_IMAGE_ID in text
    assert 'DONOR_IMAGE_TAG=' in text
    assert '--build-arg "DONOR_IMAGE=${DONOR_IMAGE_TAG}"' in text
    assert '"${DONOR_IMAGE_TAG}" --format \'{{.Id}}\'' in text


def test_manifest_records_cupy_provenance_and_companion_resolution():
    value = json.loads(MANIFEST.read_text())
    cupy = value["cupy"]
    assert cupy["distribution"] == CUPY_DISTRIBUTION
    assert cupy["version"] == CUPY_VERSION
    assert cupy["donor_image_id"] == DONOR_IMAGE_ID
    assert cupy["source_path"] == DONOR_SITE_PACKAGES
    assert cupy["target_path"] == VENV_SITE_PACKAGES
    assert cupy["packages"] == list(CUPY_PACKAGES)
    assert cupy["dist_info"] == CUPY_DIST_INFO
    assert cupy["record_sha256"] == CUPY_RECORD_SHA256
    assert cupy["tree_sha256"] == CUPY_TREE_SHA256
    assert cupy["file_count"] == CUPY_FILE_COUNT
    assert "lmcache/v1/platform/cuda/cache_context.py" in cupy["call_site"]
    assert "ExternalStream" in cupy["call_site_api"]

    # Every declared runtime dependency must already be in the protected base,
    # so the port copies CuPy alone and downgrades nothing.
    companions = cupy["companion_requirements"]
    assert companions["numpy<2.6,>=2.0"] == {
        "installed": "2.1.0",
        "action": "already-present",
    }
    assert companions["cuda-pathfinder==1.*,>=1.3.3"] == {
        "installed": "1.6.0",
        "action": "already-present",
    }
    assert all(
        entry["action"] == "already-present" for entry in companions.values()
    )


def test_verifier_covers_the_cupy_gpu_cache_context_call_site():
    text = VERIFIER.read_text()
    for contract in (
        f'"{CUPY_DISTRIBUTION}": "{CUPY_VERSION}"',
        "verify_cupy",
        CUPY_DIST_INFO,
        CUPY_RECORD_SHA256,
        "ExternalStream",
        "launch_host_func",
        "lmcache.v1.platform.cuda.cache_context",
        "GPUCacheContext",
    ):
        assert contract in text, contract


def test_lane_sources_compile_and_shell_parses():
    assert subprocess.run(["bash", "-n", str(BUILD)], check=False).returncode == 0
    for path in (VERIFIER, CONNECTOR_EDIT):
        assert (
            subprocess.run(
                [sys.executable, "-m", "py_compile", str(path)], check=False
            ).returncode
            == 0
        )
    assert README.read_text().startswith("# GLM-5.3 official LMCache port\n")
