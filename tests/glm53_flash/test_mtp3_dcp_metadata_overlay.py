from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/mtp3-dcp-metadata-overlay"
PATCH = LANE / "patch_vllm_mtp3_dcp_metadata.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"
BASE_IMAGE_ID = (
    "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
)
BASE_IMAGE_TAG = "glm53-official-fp8-performance:cumem-context-preserving"


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_mtp3_dcp_patch", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_b12x_draft_decode_metadata_fusion_is_disabled_for_dcp4():
    patcher = load_patch()
    namespace: dict[str, object] = {}
    exec(
        "def configure(self):\n" + textwrap.indent(patcher.B12X_NEW, "    "),
        namespace,
    )
    configure = namespace["configure"]

    dcp1 = SimpleNamespace(
        requires_glm_next_selector_metadata=True,
        dcp_world_size=1,
    )
    dcp4 = SimpleNamespace(
        requires_glm_next_selector_metadata=True,
        dcp_world_size=4,
    )
    non_glm = SimpleNamespace(
        requires_glm_next_selector_metadata=False,
        dcp_world_size=1,
    )
    configure(dcp1)
    configure(dcp4)
    configure(non_glm)

    assert dcp1.supports_draft_decode_metadata_update is True
    assert dcp4.supports_draft_decode_metadata_update is False
    assert non_glm.supports_draft_decode_metadata_update is False


class FakeMask:
    def __init__(self, values: list[bool]):
        self.values = values

    def all(self) -> bool:
        return all(self.values)


class FakeVector:
    def __init__(self, values: list[int]):
        self.values = values

    def __getitem__(self, value: slice):
        return FakeVector(self.values[value])

    def __ge__(self, other: "FakeVector") -> FakeMask:
        return FakeMask([left >= right for left, right in zip(self.values, other.values)])


def _uniform_decode_runner(patcher, computed: list[int], prompts: list[int]):
    namespace: dict[str, object] = {}
    exec(
        "class Runner:\n" + textwrap.indent(patcher.RUNNER_NEW, "    "),
        namespace,
    )
    runner = namespace["Runner"]()
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=FakeVector(computed),
        num_prompt_tokens=FakeVector(prompts),
    )
    return runner


def _is_uniform(runner, *, num_reqs: int, force: bool | None = None) -> bool:
    return runner._is_uniform_decode(
        max_num_scheduled_tokens=4,
        uniform_decode_query_len=4,
        num_tokens=4 * num_reqs,
        num_reqs=num_reqs,
        force_uniform_decode=force,
    )


def test_uniform_decode_rejects_prefill_shape_aliases():
    patcher = load_patch()

    assert _is_uniform(
        _uniform_decode_runner(patcher, [9, 12], [8, 8]),
        num_reqs=2,
    )
    assert not _is_uniform(
        _uniform_decode_runner(patcher, [0], [4]),
        num_reqs=1,
    ), "K+1-token fresh prefill aliased the speculative decode shape"
    assert not _is_uniform(
        _uniform_decode_runner(patcher, [5], [9]),
        num_reqs=1,
    ), "final chunk of chunked prefill aliased the decode shape"
    assert not _is_uniform(
        _uniform_decode_runner(patcher, [9, 0], [8, 4]),
        num_reqs=2,
    ), "mixed prefill/decode batch was classified as uniform decode"
    assert _is_uniform(
        _uniform_decode_runner(patcher, [0], [4]),
        num_reqs=1,
        force=True,
    ), "capture-time force override must remain authoritative"


def test_overlay_is_hash_gated_python_only_and_fail_closed():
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
    assert patcher.BEFORE_SHA256 == {
        patcher.B12X_RELATIVE: (
            "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
        ),
        patcher.RUNNER_RELATIVE: (
            "699ecba3b6cc4a96d32621ee00d078b9dde8f4f82844ac2c5d8ec40c5e81a9e7"
        ),
    }
    assert patcher.AFTER_SHA256 == {
        patcher.B12X_RELATIVE: (
            "93b26f69fc42389c23e5049fa3eff7b90f9cb0d2013934fdfec85d69985b0db6"
        ),
        patcher.RUNNER_RELATIVE: (
            "c544542178d9056323d1968700cd913935ac0078ac994c69ebd27da606158ec7"
        ),
    }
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
        assert forbidden not in build
    for contract in (
        "FULL_DECODE_ONLY",
        "UNIFORM_BATCH",
        "supports_draft_decode_metadata_update",
        "num_computed_tokens_cpu",
        "num_prompt_tokens",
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
