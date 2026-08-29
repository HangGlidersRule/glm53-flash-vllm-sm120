from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/uniform-decode-prefill-guard-overlay"
PATCH = LANE / "patch_vllm_uniform_decode_guard.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"
BASE_IMAGE_ID = (
    "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
)
BASE_IMAGE_TAG = "glm53-official-fp8-performance:cumem-context-preserving"


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_uniform_decode_patch", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runner_type(patcher):
    def compute_iteration_details(output):
        return SimpleNamespace(num_ctx_requests=output.num_ctx_requests)

    namespace = {"compute_iteration_details": compute_iteration_details}
    exec(
        "class Runner:\n"
        + textwrap.indent(patcher.UNIFORM_DECODE_NEW, "    "),
        namespace,
    )
    return namespace["Runner"]


def classify(runner, *, num_ctx_requests: int, num_reqs: int = 1) -> bool:
    output = SimpleNamespace(num_ctx_requests=num_ctx_requests)
    force = runner._compute_force_uniform_decode(output, is_hybrid=True)
    return runner._is_uniform_decode(
        max_num_scheduled_tokens=4,
        uniform_decode_query_len=4,
        num_tokens=4 * num_reqs,
        num_reqs=num_reqs,
        force_uniform_decode=force,
    )


def test_fresh_k_plus_one_prefill_is_rejected():
    runner = runner_type(load_patch())
    assert not classify(runner, num_ctx_requests=1)


def test_chunked_prefill_is_rejected():
    runner = runner_type(load_patch())
    assert not classify(runner, num_ctx_requests=1)


def test_mixed_prefill_decode_is_rejected():
    runner = runner_type(load_patch())
    assert not classify(runner, num_ctx_requests=1, num_reqs=2)


def test_true_uniform_decode_is_preserved():
    runner = runner_type(load_patch())
    assert classify(runner, num_ctx_requests=0)


def test_forced_capture_override_is_preserved():
    runner = runner_type(load_patch())
    assert runner._is_uniform_decode(
        max_num_scheduled_tokens=1,
        uniform_decode_query_len=4,
        num_tokens=1,
        num_reqs=1,
        force_uniform_decode=True,
    )


def test_overlay_is_hash_gated_python_only_and_preserves_metadata_behavior():
    patcher = load_patch()
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text()
    verifier = VERIFIER.read_text()

    assert f"ARG BASE_IMAGE={BASE_IMAGE_TAG}" in dockerfile
    assert f"ARG BASE_IMAGE_ID={BASE_IMAGE_ID}" in dockerfile
    assert dockerfile.count("FROM ${BASE_IMAGE}") == 1
    assert dockerfile.count("\nRUN ") == 1
    assert "\nCOPY " not in dockerfile
    assert "RUN --mount=type=bind" in dockerfile
    assert f'BASE_IMAGE_TAG="{BASE_IMAGE_TAG}"' in build
    assert f'BASE_IMAGE_ID="{BASE_IMAGE_ID}"' in build
    assert patcher.BEFORE_SHA256 == (
        "699ecba3b6cc4a96d32621ee00d078b9dde8f4f82844ac2c5d8ec40c5e81a9e7"
    )
    assert patcher.AFTER_SHA256 != "TO_BE_COMPUTED"

    patched = patcher.patched_text(
        patcher.IMPORT_OLD
        + patcher.UNIFORM_DECODE_OLD
        + patcher.DISPATCH_OLD
        + patcher.CALL_OLD
    )
    assert "compute_iteration_details" in patched
    assert "force_uniform_decode=force_uniform_decode" in patched
    assert "supports_draft_decode_metadata_update" not in PATCH.read_text()

    for forbidden in (
        "pip install",
        "nvcc",
        "cmake",
        "attentioncgsupport.always",
    ):
        assert forbidden not in dockerfile.lower()
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
    ):
        assert forbidden not in build.lower()
    for contract in (
        "FULL_DECODE_ONLY",
        "UNIFORM_BATCH",
        "B12X_STABLE_SHA256",
        "supports_draft_decode_metadata_update",
        "forced capture override",
    ):
        assert contract in verifier
    assert subprocess.run(["bash", "-n", str(BUILD)], check=False).returncode == 0
    for path in (PATCH, VERIFIER):
        assert (
            subprocess.run(
                [sys.executable, "-m", "py_compile", str(path)],
                check=False,
            ).returncode
            == 0
        )
