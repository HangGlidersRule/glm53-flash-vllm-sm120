from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/truthful-full-piecewise-overlay"
PATCH = LANE / "patch_vllm_truthful_graph_dispatch.py"
LAUNCHER = LANE / "serve-glm53-official-fp8"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"
BASE_IMAGE_ID = (
    "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
)
BASE_IMAGE_TAG = "glm53-official-fp8-performance:cumem-context-preserving"


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_truthful_graph_patch", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeMode:
    FULL = "FULL"
    PIECEWISE = "PIECEWISE"


class FakeLogger:
    def __init__(self) -> None:
        self.records: list[tuple[object, ...]] = []

    def info(self, _message: str, *args: object) -> None:
        self.records.append(args)


def route_guard(patcher):
    logger = FakeLogger()
    namespace = {"CUDAGraphMode": FakeMode, "logger": logger}
    exec(
        "def guard(force_uniform_decode, cudagraph_mode, batch_desc):\n"
        + textwrap.indent(patcher.ROUTE_GUARD_BODY, "    "),
        namespace,
    )
    return namespace["guard"], logger


@pytest.mark.parametrize(
    ("scenario", "force_uniform_decode", "mode", "expected_route"),
    [
        ("fresh-k-plus-one-prefill", False, FakeMode.PIECEWISE, "prefill-or-mixed"),
        ("final-chunked-prefill", False, FakeMode.PIECEWISE, "prefill-or-mixed"),
        ("mixed-prefill-decode", False, FakeMode.PIECEWISE, "prefill-or-mixed"),
        ("true-decode", None, FakeMode.FULL, "uniform-decode"),
        ("mtp3-spec-verify", None, FakeMode.FULL, "uniform-decode"),
    ],
)
def test_dispatch_guard_logs_truthful_routes(
    scenario: str,
    force_uniform_decode: bool | None,
    mode: str,
    expected_route: str,
):
    patcher = load_patch()
    guard, logger = route_guard(patcher)
    descriptor = SimpleNamespace(num_tokens=4, num_reqs=1)

    guard(force_uniform_decode, mode, descriptor)

    assert logger.records == [
        (expected_route, mode, descriptor.num_tokens, descriptor.num_reqs)
    ], scenario


def test_prefill_route_fails_closed_before_entering_full_graph():
    guard, logger = route_guard(load_patch())

    with pytest.raises(RuntimeError, match="prefill or mixed batch.*FULL"):
        guard(False, FakeMode.FULL, SimpleNamespace(num_tokens=4, num_reqs=1))

    assert logger.records == []


def test_patch_is_hash_gated_and_inserts_guard_after_dispatch():
    patcher = load_patch()
    assert patcher.BEFORE_SHA256 == (
        "699ecba3b6cc4a96d32621ee00d078b9dde8f4f82844ac2c5d8ec40c5e81a9e7"
    )
    assert patcher.AFTER_SHA256 not in {
        "TO_BE_COMPUTED",
        "0" * 64,
    }
    patched = patcher.patched_text(
        patcher.IMPORT_OLD
        + patcher.UNIFORM_DECODE_OLD
        + patcher.DISPATCH_CALL_OLD
        + patcher.DISPATCH_RESULT_OLD.replace(patcher.DISPATCH_CALL_OLD, "").replace(
            patcher.FORCE_CALL_NEW,
            patcher.FORCE_CALL_OLD,
        )
        + patcher.EXISTING_DEBUG_LOG
    )
    assert "compute_iteration_details(scheduler_output)" in patched
    assert "force_uniform_decode=force_uniform_decode" in patched
    assert patched.index("GLM53_CUDAGRAPH_DISPATCH") < patched.index(
        "Running batch with cudagraph_mode"
    )
    assert "CUDAGraphMode.FULL" in patched
    assert "AttentionCGSupport.ALWAYS" not in PATCH.read_text()


def _graph_config(line: str) -> dict[str, object]:
    payload = line.split("--compilation-config ", 1)[1].split("'", 2)[1]
    return json.loads(payload)


def test_launcher_requests_full_with_partitioned_piecewise_fallback():
    launcher = LAUNCHER.read_text()
    graph_lines = [
        line.strip()
        for line in launcher.splitlines()
        if "graph_args=(--compilation-config" in line
    ]
    assert len(graph_lines) == 2
    assert all(
        _graph_config(line)
        == {
            "cudagraph_mode": "FULL",
            "use_inductor_graph_partition": True,
        }
        for line in graph_lines
    )
    assert "--decode-context-parallel-size \"${DCP_SIZE}\"" in launcher
    assert "--cp-kv-cache-interleave-size 4" in launcher
    assert "--max-model-len 1048576" in launcher
    assert "--max-num-seqs \"${max_num_seqs}\"" in launcher
    assert '"num_speculative_tokens":%s' in launcher
    assert "VLLM_ENABLE_PCIE_ALLREDUCE" in launcher
    assert "official-fp8-mtp5-eager-rollback" in launcher
    assert "graph_args=(--enforce-eager)" in launcher


def test_thin_image_contract_is_truthful_and_non_mutating():
    patcher = load_patch()
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text().lower()
    verifier = VERIFIER.read_text()

    assert f"ARG BASE_IMAGE={BASE_IMAGE_TAG}" in dockerfile
    assert f"ARG BASE_IMAGE_ID={BASE_IMAGE_ID}" in dockerfile
    assert dockerfile.count("FROM ${BASE_IMAGE}") == 1
    assert dockerfile.count("\nRUN ") == 1
    assert "\nCOPY " not in dockerfile
    assert "RUN --mount=type=bind" in dockerfile
    assert f'BASE_IMAGE_TAG="{BASE_IMAGE_TAG}"' in BUILD.read_text()
    assert f'BASE_IMAGE_ID="{BASE_IMAGE_ID}"' in BUILD.read_text()
    assert "FULL_AND_PIECEWISE" in verifier
    assert "UNIFORM_BATCH" in verifier
    assert "AttentionCGSupport.ALWAYS" not in verifier
    assert patcher.AFTER_SHA256 in verifier

    for forbidden in ("pip install", "nvcc", "cmake"):
        assert forbidden not in dockerfile.lower()
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
    ):
        assert forbidden not in build
    assert subprocess.run(["bash", "-n", str(BUILD)], check=False).returncode == 0
    for path in (PATCH, VERIFIER):
        assert (
            subprocess.run(
                [sys.executable, "-m", "py_compile", str(path)],
                check=False,
            ).returncode
            == 0
        )
