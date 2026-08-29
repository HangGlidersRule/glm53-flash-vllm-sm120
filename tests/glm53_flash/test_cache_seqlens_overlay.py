from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/cache-seqlens-overlay"
PATCH = LANE / "patch_vllm_cache_seqlens.py"
WORKSPACE_PATCH = LANE / "patch_vllm_profile_workspace.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
MANIFEST = LANE / "source-manifest.json"
VERIFIER = LANE / "verify_image.py"
LAUNCHER = LANE / "serve-official-fp8"
CANONICAL_LAUNCHER = ROOT / "docker/glm53-flash/b12x-owned/serve-official-fp8"
BASE_IMAGE_ID = (
    "sha256:32c3cdc917d649fad0877c3bc96828df1fd00579e3c07ec27ac6b2427476beff"
)
BASE_IMAGE_TAG = "glm53-official-fp8-performance:479f2ee-b12x2fcf23a"
SOURCE_AFTER_SHA256 = "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
WORKSPACE_SOURCE_AFTER_SHA256 = (
    "85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf"
)


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_cache_seqlens_patch", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_workspace_patch():
    spec = importlib.util.spec_from_file_location(
        "glm53_profile_workspace_patch", WORKSPACE_PATCH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_overlay_is_hash_gated_python_only_cached_layer():
    patcher = load_patch()
    workspace_patcher = load_workspace_patch()
    manifest = json.loads(MANIFEST.read_text())
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text().lower()

    assert manifest["base_image_id"] == BASE_IMAGE_ID
    assert manifest["patch"]["sha256"] == hashlib.sha256(PATCH.read_bytes()).hexdigest()
    assert manifest["patch"]["source_before_sha256"] == patcher.BEFORE_SHA256
    assert manifest["patch"]["source_after_sha256"] == SOURCE_AFTER_SHA256
    assert manifest["workspace_patch"] == {
        "file": "patch_vllm_profile_workspace.py",
        "sha256": hashlib.sha256(WORKSPACE_PATCH.read_bytes()).hexdigest(),
        "source_before_sha256": workspace_patcher.BEFORE_SHA256,
        "source_after_sha256": WORKSPACE_SOURCE_AFTER_SHA256,
        "boundary": "vllm B12X C4 indexer profile reservation",
        "reason": (
            "the live paged top-k path never materializes full logits, so profiling "
            "must not reserve an 8192-by-1M float32 tensor"
        ),
    }
    assert manifest["runtime_profile"] == {
        "file": "serve-official-fp8",
        "sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
    }
    assert LAUNCHER.read_bytes() == CANONICAL_LAUNCHER.read_bytes()
    assert manifest["contracts"] == {
        "max_model_len": 1048576,
        "max_num_seqs": 8,
        "max_num_batched_tokens_exercised": [4096, 8192],
        "mtp_tokens": 3,
        "dcp_profiles_exercised": [1, 4],
        "live_prefill_decode_shared_builder": True,
        "checkpoint": "official-fp8-unchanged",
    }
    assert manifest["qualification"]["live_passed"] == {
        "decode_context_parallel_size": 1,
        "max_num_batched_tokens": 4096,
        "requested_cudagraph_mode": "FULL",
        "effective_cudagraph_mode": "FULL_DECODE_ONLY",
    }
    assert manifest["qualification"]["unqualified"] == {
        "decode_context_parallel_size": 4,
        "max_num_batched_tokens": 8192,
        "reason": (
            "B12X indexer graph profiling requested an 8 GiB workspace per GPU "
            "with approximately 4.3 GiB free"
        ),
    }
    assert f"ARG BASE_IMAGE={BASE_IMAGE_TAG}" in dockerfile
    assert dockerfile.count("FROM ${BASE_IMAGE}") == 1
    assert f'BASE_IMAGE_TAG="{BASE_IMAGE_TAG}"' in BUILD.read_text()
    assert "COPY --chmod=0555 patch_vllm_profile_workspace.py" in dockerfile
    assert "COPY --chmod=0555 serve-official-fp8" in dockerfile
    assert dockerfile.count("patch-glm53-profile-workspace") == 3
    assert "official-fp8-mtp3-dcp1-speed" in BUILD.read_text()
    assert (
        '"$(docker image inspect "${BASE_IMAGE_TAG}" --format \'{{.Id}}\')"'
        in BUILD.read_text()
    )
    assert '--build-arg "BASE_IMAGE=${BASE_IMAGE_TAG}"' in BUILD.read_text()
    assert "pip install" not in dockerfile
    assert "nvcc" not in dockerfile.lower()
    assert "cmake" not in dockerfile.lower()
    assert "no-full-logits-reservation" in dockerfile
    assert "no-full-logits-reservation" in BUILD.read_text()
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
    ):
        assert forbidden not in build


def _patched_fixture(tmp_path: Path):
    patcher = load_patch()
    root = tmp_path / "vllm"
    source = root / patcher.RELATIVE
    source.parent.mkdir(parents=True)
    original = "\n".join(old for old, _ in patcher.REPLACEMENTS)
    source.write_text(original)
    patcher.BEFORE_SHA256 = hashlib.sha256(source.read_bytes()).hexdigest()
    patcher.patch(root)
    return source.read_text()


def _load_request_helper(text: str):
    helper = (
        "def _request_cache_seq_lens("
        + text.split("def _request_cache_seq_lens(", 1)[1].split(
            "\n\nclass B12xMLASparseBackend", 1
        )[0]
    )
    namespace = {}
    exec("from __future__ import annotations\n" + helper, namespace)
    return namespace["_request_cache_seq_lens"]


class FakeVector:
    def __init__(self, rows: int):
        self.rows = rows
        self.ndim = 1
        self.shape = (rows,)

    def numel(self):
        return self.rows

    def __getitem__(self, value):
        assert isinstance(value, slice)
        return FakeVector(min(value.stop, self.rows))

    def contiguous(self):
        return self


@pytest.mark.parametrize(
    ("num_reqs", "num_tokens"),
    [
        (8, 8192),  # DCP1/full-graph/MTP3 autotune and chunked prefill
        (3, 6144),  # live multi-request chunked prefill
        (8, 32),  # live MTP3 decode: four query rows per request
    ],
)
def test_request_cache_seqlens_are_never_query_token_shaped(
    tmp_path, num_reqs, num_tokens
):
    text = _patched_fixture(tmp_path)
    helper = _load_request_helper(text)
    metadata = SimpleNamespace(
        num_reqs=num_reqs,
        seq_lens=FakeVector(num_reqs),
        cache_seq_lens_per_token=FakeVector(num_tokens),
    )

    # The removed producer failed exactly this B12X max_batch gate.
    with pytest.raises(ValueError, match=rf"rows {num_tokens} exceed capacity 8"):
        old_rows = metadata.cache_seq_lens_per_token.numel()
        if old_rows > 8:
            raise ValueError(f"cache_seqlens_int32 rows {old_rows} exceed capacity 8")

    request_lens = helper(metadata, max_seqs=8)
    assert request_lens.numel() == num_reqs


def test_request_cache_seqlens_fail_closed_above_scheduler_capacity(tmp_path):
    helper = _load_request_helper(_patched_fixture(tmp_path))
    metadata = SimpleNamespace(num_reqs=8192, seq_lens=FakeVector(8192))

    with pytest.raises(ValueError, match="rows=8192, capacity=8"):
        helper(metadata, max_seqs=8)


def test_profile_workspace_drops_only_stale_full_logits_reservation(tmp_path):
    patcher = load_workspace_patch()
    root = tmp_path / "vllm"
    source = root / patcher.RELATIVE
    source.parent.mkdir(parents=True)
    original = (
        "def reserve():\n"
        "    current_workspace_manager().get_simultaneous(*plan.shapes_and_dtypes())\n"
        + patcher.OLD
        + "    return workspace_k_rows\n"
    )
    source.write_text(original)
    patcher.BEFORE_SHA256 = hashlib.sha256(source.read_bytes()).hexdigest()
    patcher.AFTER_SHA256 = hashlib.sha256(
        original.replace(patcher.OLD, "").encode()
    ).hexdigest()

    assert patcher.patch(root) == patcher.AFTER_SHA256
    patched = source.read_text()
    assert patcher.OLD not in patched
    assert "get_simultaneous(*plan.shapes_and_dtypes())" in patched
    assert "return workspace_k_rows" in patched


def test_overlay_verifier_separates_static_coverage_from_live_qualification():
    text = VERIFIER.read_text()
    for token in (
        "cache_seqlens=request-rows<=8",
        "live-qualified=DCP1/MTP3/1M/batch4096/FULL_DECODE_ONLY",
        "DCP4/batch8192=unqualified",
        "cache_seq_lens_per_token_buffer",
        "profile-workspace=bounded",
        "stale full-logits profile reservation remains",
        "workspace_k_rows=self.max_model_len",
    ):
        assert token in text
