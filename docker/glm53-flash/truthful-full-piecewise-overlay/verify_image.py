#!/usr/bin/env python3
"""GPU-free verification for truthful GLM FULL_AND_PIECEWISE routing."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path

BASE_IMAGE_ID = "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
SOURCE_ROOT = Path("/opt/glm53-src/vllm")
RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
RUNNER_SHA256 = "1d086b47d4b10c1a9566ea66a4d6fb8becf676a1ec44be83c9265e72391e103e"
LAUNCHER = Path("/usr/local/bin/serve-glm53-official-fp8")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_sources() -> None:
    installed_root = Path(sysconfig.get_paths()["purelib"])
    source = SOURCE_ROOT / RUNNER_RELATIVE
    installed = installed_root / RUNNER_RELATIVE
    require(source.is_file(), f"missing source file: {source}")
    require(installed.is_file(), f"missing installed file: {installed}")
    require(source.read_bytes() == installed.read_bytes(), "installed runner drift")
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == RUNNER_SHA256,
        "patched runner digest mismatch",
    )
    runner = source.read_text()
    require("GLM53_CUDAGRAPH_DISPATCH" in runner, "dispatch log is missing")
    require(
        "prefill or mixed batch was dispatched to a FULL decode graph" in runner,
        "prefill FULL fail-closed guard is missing",
    )
    require(
        "compute_iteration_details(scheduler_output)" in runner,
        "upstream prompt-state guard was not preserved",
    )
    require(
        os.environ.get("GLM53_TRUTHFUL_GRAPHS_BASE_IMAGE_ID") == BASE_IMAGE_ID,
        "overlay base image ID mismatch",
    )


def _render(profile: str, allreduce: str) -> tuple[list[str], str]:
    env = os.environ.copy()
    env["GLM53_RUNTIME_PROFILE"] = profile
    env["B12X_PCIE_ALLREDUCE"] = allreduce
    rendered = subprocess.check_output(
        [str(LAUNCHER), "--render-argv"],
        env=env,
        text=True,
    ).splitlines()
    return shlex.split(rendered[0]), rendered[1]


def _compilation_config(argv: list[str]) -> dict[str, object]:
    index = argv.index("--compilation-config")
    return json.loads(argv[index + 1])


def verify_launcher() -> None:
    for profile, allreduce in (
        ("official-fp8-mtp3-performance", "0"),
        ("official-fp8-mtp3-performance-ar", "1"),
    ):
        argv, rendered_env = _render(profile, allreduce)
        require(
            _compilation_config(argv)
            == {
                "cudagraph_mode": "FULL",
                "use_inductor_graph_partition": True,
            },
            f"{profile} does not request partitioned FULL graphs",
        )
        require("--decode-context-parallel-size" in argv, "DCP4 argument missing")
        require("--cp-kv-cache-interleave-size" in argv, "interleave4 missing")
        require(argv[argv.index("--max-model-len") + 1] == "1048576", "1M changed")
        require(
            '"num_speculative_tokens":3' in argv[argv.index("--speculative-config") + 1],
            "MTP3 changed",
        )
        require(
            rendered_env == f"VLLM_ENABLE_PCIE_ALLREDUCE={allreduce}",
            f"{profile} TP all-reduce contract changed",
        )


def verify_runtime_contracts() -> None:
    from vllm.config import CompilationMode
    from vllm.config.compilation import CUDAGraphMode, CompilationConfig
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn
    from vllm.v1.attention.backends.mla import b12x_mla_sparse

    require(
        gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(None, None)
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "GDN must remain fail-closed as UNIFORM_BATCH",
    )
    require(
        b12x_mla_sparse.B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support(
            None, None
        )
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "GLM B12X must remain fail-closed as UNIFORM_BATCH",
    )

    config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.FULL,
        use_inductor_graph_partition=True,
    )
    config.set_splitting_ops_for_v1(all2all_backend="allgather_reducescatter")
    require(
        config.splitting_ops_contain_attention(),
        "attention did not remain a stable piecewise partition",
    )
    effective = config.resolve_cudagraph_mode_and_sizes(
        backend.AttentionCGSupport.UNIFORM_BATCH,
        "GDNAttentionBackend",
    )
    require(
        effective is CUDAGraphMode.FULL_AND_PIECEWISE,
        f"expected FULL_AND_PIECEWISE, got {effective}",
    )


def main() -> int:
    verify_sources()
    verify_launcher()
    verify_runtime_contracts()
    print(
        "PASS GLM Phase A: decode/spec FULL; prefill/mixed PIECEWISE; "
        "GDN UNIFORM_BATCH; mixed FULL unclaimed"
    )
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
