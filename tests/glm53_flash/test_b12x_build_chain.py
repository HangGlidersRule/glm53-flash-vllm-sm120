from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/b12x-owned"


def load_verifier():
    path = LANE / "verify_image.py"
    spec = importlib.util.spec_from_file_location("b12x_public_verifier", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_component_sources_are_exactly_pinned():
    manifest = json.loads((LANE / "source-manifest.json").read_text())
    expected = {
        "vllm": "479f2eef391516a6e5aedafc5783867b6b77ade9",
        "b12x": "2fcf23a0ce269be27b2e03fece73d46e90e6aeea",
        "flashinfer": "1ac6942776b383c6b03c7a5805a22e72a3e3349f",
        "cutlass": "6c65a175668952f09bcbf66cb97a8de1b734b4a0",
    }
    assert {
        name: manifest["sources"][name]["commit"] for name in expected
    } == expected
    for source in manifest["sources"].values():
        assert len(source["tree"]) == 40


def test_public_manifest_preserves_d10_base_contract():
    manifest = json.loads((LANE / "source-manifest.json").read_text())
    runtime = manifest["runtime"]
    assert runtime["weights"] == "official-fp8-unchanged"
    assert runtime["selective_fp8"] == "checkpoint-modules-to-not-convert"
    assert runtime["tensor_parallel_size"] == 4
    assert runtime["decode_context_parallel_size"] == 4
    assert runtime["cp_kv_cache_interleave_size"] == 4
    assert runtime["b12x_pcie_allreduce"] is True
    assert runtime["cutlass_block_fp8"]["architecture"] == "sm_120a"


def test_build_preserves_cutlass_sparse_and_selective_fp8_overlays():
    dockerfile = (LANE / "Dockerfile").read_text()
    for source in (
        "patch_vllm_cutlass.py",
        "patch_vllm_sparse_workspace.py",
        "patch_vllm_fp8_ignore.py",
        "patch_vllm_linear_fallback.py",
    ):
        assert source in dockerfile
        assert (LANE / source).is_file()
    assert "benchmark-receipt" not in dockerfile
    assert "docker-compose" not in dockerfile


def test_verifier_accepts_curated_manifest():
    verifier = load_verifier()
    verifier.verify_manifest(LANE / "source-manifest.json")


def test_build_and_launch_shell_are_syntactically_valid():
    for path in (LANE / "build.sh", LANE / "serve-official-fp8"):
        assert subprocess.run(["bash", "-n", str(path)], check=False).returncode == 0
