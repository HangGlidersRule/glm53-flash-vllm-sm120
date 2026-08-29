#!/usr/bin/env python3
"""Fail-closed verifier for the owned GLM-5.3 B12X TP4 image."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping

RUNTIME_MARKER = "GLM53_B12X_RUNTIME_VERIFIED"
BASE_DIGEST = "sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77"
NVIDIA_PYTORCH_VERSION = "2.13.0a0+9186a08b2c.nv26.07"
NVIDIA_CUDA_VERSION = "13.3"
VLLM_COMMIT = "479f2eef391516a6e5aedafc5783867b6b77ade9"
VLLM_TREE = "bbe1d1f078ef027e93b2eb7f0a9db04a5b52a956"
VLLM_VERSION = "0.1.dev0+glm53.fp8perf.479f2ee"
B12X_COMMIT = "2fcf23a0ce269be27b2e03fece73d46e90e6aeea"
B12X_TREE = "58a046fc8faa747346f40f87166cda7e0f67ff47"
FLASHINFER_COMMIT = "1ac6942776b383c6b03c7a5805a22e72a3e3349f"
FLASHINFER_TREE = "641389e5ae3d06d7e29d22bfd42d78f0d016e78f"
CUTLASS_VERSION = "4.6.2"
CUTLASS_COMMIT = "6c65a175668952f09bcbf66cb97a8de1b734b4a0"
CUTLASS_TREE = "52d7e0df80589e84c4c7c08eba864e4c00a3f64a"
SOURCE_ROOT = Path("/opt/glm53-src")
MANIFEST = Path("/opt/glm53-runtime/source-manifest.json")
QUALIFIER = Path("/usr/local/bin/qualify-cutlass-sm120-fp8")
SELECTIVE_FP8_VERIFIER = Path("/usr/local/bin/verify-glm53-selective-fp8")
LAUNCHER = Path("/usr/local/bin/serve-glm53-official-fp8")

SOURCE_HASHES = {
    "vllm/vllm/models/glm5next/nvidia/pooled_indexer.py": (
        "aa7fd29b202c0925bead38c65e9553bfa4167d2e05c82766636558454305859e"
    ),
    "vllm/vllm/models/glm5next/nvidia/ops/glm_kpool.py": (
        "e55dfe35c00ab6502b2b72e110cc74bb7f1c0d4e19a5fdb5ddf878b1dd0b8a8e"
    ),
    "vllm/vllm/v1/attention/backends/mla/b12x_mla_sparse.py": (
        "519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914"
    ),
    "vllm/vllm/v1/attention/backends/mla/b12x_indexer.py": (
        "4e5198ccd5ec8ad3cc62d99adc194719e81555575def77ddb84ef98cf4967ff5"
    ),
    "vllm/vllm/v1/kv_cache_interface.py": (
        "72acc5ae3f61f7ecbebdb3a3a16b7c69c064d6fd7af23a1fcc3cf946bdaee952"
    ),
    "vllm/vllm/v1/worker/gpu/spec_decode/speculator.py": (
        "64407e596985e7c3928a6abbfd67f79ea4cb6477fcc0de8f279d444b40b8de08"
    ),
    "vllm/vllm/distributed/device_communicators/b12x_pcie_all_reduce.py": (
        "e953a49999995d080042637c8d79861813f7167c893a08001d986111c1f4ecd7"
    ),
    "vllm/vllm/models/glm5next/nvidia/model.py": (
        "8d784a7e190cff950f64e20d0b14eeda8507cd5dcc5ca4d1c3e36037ea48ef5b"
    ),
    "b12x/b12x/attention/sparse_mla/__init__.py": (
        "a10e95fbf8f9abbaaaf9dafcd3a9d4dfe13cdef1360c22888823ee937510f658"
    ),
    "b12x/b12x/attention/dsa_indexer/__init__.py": (
        "f60e8f9d07a1bcd8ac2f484dff8f5e47ca7a9e11248d740896e7bc1a7ed5116b"
    ),
    "b12x/b12x/comm/pcie/api.py": (
        "cf9dfdba53601e3418a7db0b3b6b0856104cb078df5e06e97ae5c91acf486c44"
    ),
    "b12x/b12x/gemm/blockscaled/__init__.py": (
        "825e8d69fac283ab49771c358671ea7b60e03a5f01a2685b0827b56480698082"
    ),
    "b12x/b12x/gemm/tensor_fp8_linear/__init__.py": (
        "15797bca470003a6f7ad05c2676169d7e87028543c328aaf9dde3164cf04a65d"
    ),
    "b12x/b12x/moe/fused_moe/__init__.py": (
        "695b9131ebe568925898a2fb54adec599f58e5d0a2980b6f70dfdcabd482dff4"
    ),
    "vllm/vllm/v1/worker/workspace.py": (
        "2e41e80d24d3f88218ba560e0ed1062da141915460f45e38f400acb57cba92d6"
    ),
    "vllm/vllm/v1/worker/gpu/cudagraph_utils.py": (
        "a6bb8f0e7e97df6892bebfcce3c3a15f264c445f205141faa80da5c3abc58dbe"
    ),
    "vllm/vllm/model_executor/layers/fused_moe/oracle/fp8.py": (
        "ab2c907457f2ccfe61cf3656efdf169dffcdd398a556b3b6502c318d832a192d"
    ),
    "vllm/vllm/model_executor/layers/quantization/fp8.py": (
        "1e964854893b2efc7e559d0cb5c611744db5c0ba99cbbc1d25d8c28a5eb80d5f"
    ),
    "vllm/vllm/model_executor/kernels/linear/__init__.py": (
        "bfd0dee4428c0cccdebaf1a4e4f0f05b1aa6be05c4c4f6bfcd39c51b23ca4cf3"
    ),
    "vllm/vllm/model_executor/kernels/linear/scaled_mm/b12x.py": (
        "032a0ce72aea45caadd72462935d7aec1348324dd589c3d5bfb6b03282ea77d1"
    ),
    "cutlass/include/cutlass/version.h": (
        "cadf2e1ab3d842f3c7ef6e663dee98cf9e394f1e03070369523ac3784680268e"
    ),
    "vllm/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py": (
        "860ae4456c73d10443776dc96ea964497203df8b9934ab6556ead4c5f1d2101b"
    ),
}

LABELS = {
    "org.opencontainers.image.base.digest": BASE_DIGEST,
    "io.github.devinkuhn.glm53.vllm.commit": VLLM_COMMIT,
    "io.github.devinkuhn.glm53.vllm.tree": VLLM_TREE,
    "io.github.devinkuhn.glm53.vllm.version": VLLM_VERSION,
    "io.github.devinkuhn.glm53.b12x.commit": B12X_COMMIT,
    "io.github.devinkuhn.glm53.b12x.tree": B12X_TREE,
    "io.github.devinkuhn.glm53.b12x.version": "1.3.0",
    "io.github.devinkuhn.glm53.flashinfer.commit": FLASHINFER_COMMIT,
    "io.github.devinkuhn.glm53.flashinfer.tree": FLASHINFER_TREE,
    "io.github.devinkuhn.glm53.flashinfer.version": "0.6.18+cu133",
    "io.github.devinkuhn.glm53.cutlass.repo": "https://github.com/NVIDIA/cutlass.git",
    "io.github.devinkuhn.glm53.cutlass.version": CUTLASS_VERSION,
    "io.github.devinkuhn.glm53.cutlass.commit": CUTLASS_COMMIT,
    "io.github.devinkuhn.glm53.cutlass.tree": CUTLASS_TREE,
    "io.github.devinkuhn.glm53.cutlass.architecture": "sm_120a",
    "io.github.devinkuhn.glm53.cutlass.qualification": "passed-exact-shape-sm120",
    "io.github.devinkuhn.glm53.source-manifest.sha256": (
        "0f8dc73ec2d28e5291be79cc6ade51b836c487401086ad19d979772fcdef4cae"
    ),
    "io.github.devinkuhn.glm53.runtime-architecture": (
        "amd64-sm120-official-fp8-mtp3-tp4-dcp1-dcp4"
    ),
    "io.github.devinkuhn.glm53.attention": "b12x-sparse-mla-dsa-indexer",
    "io.github.devinkuhn.glm53.weights": "official-fp8-unchanged",
    "io.github.devinkuhn.glm53.linear": "b12x-fp8",
    "io.github.devinkuhn.glm53.target-moe": "humming-fp8-b12x-unavailable",
    "io.github.devinkuhn.glm53.draft": "mtp3-b12x-attention-humming-fp8-moe",
    "io.github.devinkuhn.glm53.cudagraph": "full-graph-owned-resources",
    "io.github.devinkuhn.glm53.sparse-workspace": "max-batch-bounded-by-max-seqs",
    "io.github.devinkuhn.glm53.pcie-allreduce": "profile-controlled-matched-ab",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def guard_torch_library_teardown(library: Any) -> bool:
    """Keep torch.library teardown from failing checks it cannot invalidate.

    Destroying a torch.library.Library clears the cached torch.ops attributes
    it defined, which re-enters torch._C._jit_get_operation. On this pinned NGC
    26.07 build that decode raises UnicodeDecodeError, so any Library finalizer
    -- at garbage collection or at interpreter exit -- can abort a run whose
    checks already passed. Clearing the cache only deletes attributes, so
    dropping that decode error changes nothing the verifier asserts on.
    Returns whether this call installed the guard.
    """
    original: Callable[..., Any] | None = getattr(
        library, "_clear_torch_ops_cache", None
    )
    if original is None or getattr(original, "glm53_guarded", False):
        return False

    def clear_torch_ops_cache(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except UnicodeDecodeError:
            return None

    clear_torch_ops_cache.glm53_guarded = True  # type: ignore[attr-defined]
    library._clear_torch_ops_cache = clear_torch_ops_cache
    return True


def verify_runtime_isolated(*, skip_device_check: bool) -> None:
    """Run the torch/vLLM checks in a child and judge it by marker and status.

    Nothing in this parent imports torch, so the broken Library teardown cannot
    reach the exit status reported to Docker. The child prints RUNTIME_MARKER
    only after every runtime assertion has passed and then leaves through
    os._exit, so the marker cannot survive a check that did not.
    """
    argv = [sys.executable, str(Path(__file__).resolve()), "--runtime-check"]
    if skip_device_check:
        argv.append("--skip-device-check")
    child = subprocess.run(argv, capture_output=True, text=True, check=False)
    sys.stderr.write(child.stderr)
    lines = [line for line in child.stdout.splitlines() if line.strip()]
    for line in lines:
        if line != RUNTIME_MARKER:
            print(line)
    require(
        child.returncode == 0,
        f"isolated runtime verification exited {child.returncode}",
    )
    require(
        bool(lines) and lines[-1] == RUNTIME_MARKER,
        "isolated runtime verification did not report completed runtime checks",
    )


def require_official_ngc_torch(version: str, cuda: str) -> None:
    require(
        version == NVIDIA_PYTORCH_VERSION,
        f"unexpected torch {version}; expected NVIDIA 26.07 {NVIDIA_PYTORCH_VERSION}",
    )
    require(cuda == NVIDIA_CUDA_VERSION, f"unexpected CUDA ABI {cuda}")


def verify_labels(labels: Mapping[str, str]) -> None:
    for key, expected in LABELS.items():
        require(labels.get(key) == expected, f"label {key} mismatch")


def verify_manifest(path: Path) -> None:
    value = json.loads(path.read_text())
    require(value["architecture"] == "linux/amd64", "manifest architecture mismatch")
    require(value["base"]["amd64_digest"] == BASE_DIGEST, "manifest base mismatch")
    require_official_ngc_torch(value["base"]["torch"], value["base"]["cuda"])
    for name, commit, tree in (
        ("vllm", VLLM_COMMIT, VLLM_TREE),
        ("b12x", B12X_COMMIT, B12X_TREE),
        ("flashinfer", FLASHINFER_COMMIT, FLASHINFER_TREE),
        ("cutlass", CUTLASS_COMMIT, CUTLASS_TREE),
    ):
        source = value["sources"][name]
        require(source["commit"] == commit, f"manifest {name} commit mismatch")
        require(source["tree"] == tree, f"manifest {name} tree mismatch")
    runtime = value["runtime"]
    require(runtime["weights"] == "official-fp8-unchanged", "FP8 weights changed")
    require(
        runtime["selective_fp8"] == "checkpoint-modules-to-not-convert",
        "checkpoint selective-FP8 routing missing",
    )
    require(runtime["tensor_parallel_size"] == 4, "manifest is not TP4")
    require(runtime["decode_context_parallel_size"] == 4, "manifest is not DCP4")
    require(
        runtime["cp_kv_cache_interleave_size"] == 4,
        "manifest is not interleave 4",
    )
    require(runtime["attention_backend"] == "B12X", "manifest is not B12X")
    require(runtime["prefix_caching"] is True, "APC was disabled")
    require(runtime["linear_backend"] == "b12x", "B12X FP8 linear is disabled")
    require(runtime["target_moe_backend"] == "humming", "target FP8 MoE mismatch")
    require(runtime["draft_attention_backend"] == "B12X", "draft attention mismatch")
    require(runtime["draft_moe_backend"] == "humming", "draft MoE mismatch")
    require(runtime["b12x_pcie_allreduce"] is True, "PCIe all-reduce mismatch")
    cutlass = runtime["cutlass_block_fp8"]
    require(cutlass["shape"] == {"m": [1, 2048], "n": 6288, "k": 4096}, "shape")
    require(cutlass["deepgemm_supported"] is False, "DeepGEMM support mismatch")
    require(
        cutlass["enablement"] == "qualified-native-sm120",
        "CUTLASS native qualification missing",
    )


def verify_sources(root: Path) -> None:
    texts: dict[str, str] = {}
    for relative, expected in SOURCE_HASHES.items():
        path = root / relative
        require(path.is_file(), f"missing pinned source {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, f"{relative} sha256 {actual}, expected {expected}")
        texts[relative] = path.read_text()

    pooled = texts["vllm/vllm/models/glm5next/nvidia/pooled_indexer.py"]
    sparse = texts["vllm/vllm/v1/attention/backends/mla/b12x_mla_sparse.py"]
    indexer = texts["vllm/vllm/v1/attention/backends/mla/b12x_indexer.py"]
    cache = texts["vllm/vllm/v1/kv_cache_interface.py"]
    mtp = texts["vllm/vllm/v1/worker/gpu/spec_decode/speculator.py"]
    allreduce = texts[
        "vllm/vllm/distributed/device_communicators/b12x_pcie_all_reduce.py"
    ]
    model = texts["vllm/vllm/models/glm5next/nvidia/model.py"]
    workspace = texts["vllm/vllm/v1/worker/workspace.py"]
    cudagraph = texts["vllm/vllm/v1/worker/gpu/cudagraph_utils.py"]
    fp8_moe = texts[
        "vllm/vllm/model_executor/layers/fused_moe/oracle/fp8.py"
    ]
    fp8 = texts["vllm/vllm/model_executor/layers/quantization/fp8.py"]
    linear_kernels = texts[
        "vllm/vllm/model_executor/kernels/linear/__init__.py"
    ]
    b12x_linear = texts[
        "vllm/vllm/model_executor/kernels/linear/scaled_mm/b12x.py"
    ]

    for token in (
        "class Glm5NextPooledIndexer",
        "_POOL_SIZE = 4",
        "_MLA_RECORD_BYTES = 528",
        "page does not contain its FP8 index tail",
        "parent_stride_pages",
        "_merge_dcp_topk",
    ):
        require(token in pooled, f"pooled-indexer contract missing: {token}")
    for token in (
        "_GLM_NEXT_CACHE_RECORD_BYTES = 528",
        "_GLM_NEXT_INDEX_TAIL_BYTES_PER_TOKEN = 132 // 4",
        "state_content_bytes=_GLM_NEXT_CACHE_RECORD_BYTES",
        "page_tail_bytes_per_token=_GLM_NEXT_INDEX_TAIL_BYTES_PER_TOKEN",
        "triton_filter_and_convert_dcp_index",
        "B12xGLM5NextMLASparseBackend",
        "supports_mtp_with_cp_non_trivial_interleave_size",
    ):
        require(token in sparse, f"B12X sparse-MLA contract missing: {token}")
    for token in (
        "class B12xIndexerBackend",
        "PAGED_INDEX_PAGE_SIZE",
        "index_topk_fp8",
        "plan_paged_schedule",
    ):
        require(token in indexer, f"B12X indexer contract missing: {token}")
    for token in (
        "state_content_bytes",
        "page_tail_bytes_per_token",
        "fixed_strides",
        "max_num_blocks_per_req",
    ):
        require(token in cache, f"packed-cache manager contract missing: {token}")
    for token in (
        "from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens",
        'getattr(self.block_tables, "cp_size", 1) > 1',
        "dcp_local_seq_lens = self.input_buffers.dcp_local_seq_lens",
    ):
        require(token in mtp, f"MTP-over-DCP metadata fix missing: {token}")
    for token in (
        "if not is_supported(device):",
        "if not self._all_ranks_succeeded(init_error):",
        "return False",
    ):
        require(token in allreduce, f"PCIe all-reduce fallback missing: {token}")
    require("_try_load_fp8_attn_proj" in model, "official FP8 loader path missing")
    for token in (
        "quant_config=None,  # MLA projections are BF16 in checkpoint",
        "doing so incorrectly quantizes",
        "modules_to_not_convert",
    ):
        require(token in model, f"selective FP8 contract missing: {token}")
    for token in (
        "collect_cuda_graph_capture_resources",
        "retain_cuda_graph_capture_resource",
    ):
        require(token in workspace, f"graph resource owner missing: {token}")
    for token in (
        "self.graph_capture_resources",
        "collect_cuda_graph_capture_resources() as resources",
    ):
        require(token in cudagraph, f"full-graph retention missing: {token}")
    require(
        "max_batch=self._max_seqs" in sparse,
        "8192 sparse workspace is not bounded by max_num_seqs",
    )
    require(
        '"b12x": Fp8MoeBackend' not in fp8_moe,
        "verifier assumptions stale: pinned vLLM unexpectedly maps FP8 MoE to B12X",
    )
    require(
        "moe_backend='{runner_backend}' is not supported for FP8 MoE" in fp8_moe,
        "FP8 MoE fail-closed contract missing",
    )
    for token in ("B12xFp8BlockScaledMMKernel", "B12xTensorFP8ScaledMMLinearKernel"):
        require(token in b12x_linear, f"B12X FP8 linear missing: {token}")
    for token in (
        "_is_checkpoint_module_ignored",
        "in_proj_qkvgfab",
        "modules_to_not_convert",
    ):
        require(token in fp8, f"selective FP8 fallback missing: {token}")
    require(
        "return filtered + [kernel for kernel in kernels if kernel not in filtered]"
        in linear_kernels,
        "explicit linear backend lacks per-shape fallback",
    )
    for token in (
        "_is_checkpoint_module_ignored",
        "language_model.model.",
        "model.language_model.",
        "fused_qkvbfg_a_proj",
        "in_proj_qkvgfab",
    ):
        require(token in fp8, f"selective FP8 routing missing: {token}")
    require("nvfp4" not in pooled.lower(), "pooled indexer forces NVFP4")
    version = texts["cutlass/include/cutlass/version.h"]
    for token in (
        "#define CUTLASS_MAJOR 4",
        "#define CUTLASS_MINOR 6",
        "#define CUTLASS_PATCH 2",
    ):
        require(token in version, f"CUTLASS version mismatch: {token}")
    require(QUALIFIER.is_file(), "missing native SM120 qualification harness")
    require(SELECTIVE_FP8_VERIFIER.is_file(), "missing selective FP8 verifier")
    require(LAUNCHER.is_file(), "missing official-FP8 profile launcher")
    require(
        hashlib.sha256(QUALIFIER.read_bytes()).hexdigest()
        == "ffa41950465980e4b64800b88e04a1a79cf89e62a893c68e090e724b81098cce",
        "SM120 qualification harness hash mismatch",
    )
    require(
        hashlib.sha256(SELECTIVE_FP8_VERIFIER.read_bytes()).hexdigest()
        == "f61e3a6e8ce8075bbe803cec2edbb2d5c8446f9caa637ce5dc39243dcf69e38e",
        "selective FP8 verifier hash mismatch",
    )


def verify_runtime(*, skip_device_check: bool) -> None:
    require(platform.machine() in ("x86_64", "amd64"), "runtime is not AMD64")
    require(importlib.metadata.version("vllm") == VLLM_VERSION, "vLLM version mismatch")
    require(importlib.metadata.version("b12x") == "1.3.0", "B12X version mismatch")
    require(
        importlib.metadata.version("flashinfer-python") == "0.6.18+cu133",
        "FlashInfer version mismatch",
    )

    import torch
    import torch.library

    require_official_ngc_torch(torch.__version__, torch.version.cuda)
    guard_torch_library_teardown(torch.library)

    sparse_mla = importlib.import_module("b12x.attention.sparse_mla")
    dsa_indexer = importlib.import_module("b12x.attention.dsa_indexer")
    pcie = importlib.import_module("b12x.comm.pcie")
    blockscaled = importlib.import_module("b12x.gemm.blockscaled")
    tensor_fp8 = importlib.import_module("b12x.gemm.tensor_fp8_linear")
    humming = importlib.import_module("humming")
    for module, names in (
        (
            sparse_mla,
            (
                "Caps",
                "ModelType",
                "plan",
                "bind",
                "run_decode",
                "run_extend",
                "compile_glm_next_mla_cache_writer",
            ),
        ),
        (
            dsa_indexer,
            (
                "Caps",
                "plan",
                "bind_paged",
                "index_topk_fp8",
                "run_persistent_topk2048",
            ),
        ),
        (pcie, ("AllReduce", "is_supported")),
        (blockscaled, ("mm_block_fp8", "is_supported")),
        (tensor_fp8, ("mm", "pack_weight", "is_supported")),
    ):
        for name in names:
            require(hasattr(module, name), f"{module.__name__}.{name} is unavailable")

    from vllm.v1.attention.backends.mla.b12x_mla_sparse import (
        B12xGLM5NextMLASparseBackend,
    )
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    require(
        B12xGLM5NextMLASparseBackend.get_name() == "B12X",
        "GLM B12X sparse backend import",
    )
    require(AttentionBackendEnum.B12X.name == "B12X", "B12X backend enum missing")
    require(os.environ.get("VLLM_ATTENTION_BACKEND") == "B12X", "B12X not selected")
    require(os.environ.get("B12X_ENABLE_FP6") == "0", "B12X FP6 weights enabled")
    require(os.environ.get("B12X_ENABLE_NVFP4") == "0", "B12X NVFP4 weights enabled")
    require(humming is not None, "Humming FP8 MoE package unavailable")
    verify_offline_kernel_config()
    if not skip_device_check:
        # Importing this submodule executes glm5next/__init__.py, which eagerly
        # imports the full model and initializes device-dependent Triton code.
        # Keep that check on the GPU path; verify_sources pins the pooler in
        # device-free Docker builds.
        from vllm.models.glm5next.nvidia.pooled_indexer import (
            Glm5NextPooledIndexer,
        )

        require(
            Glm5NextPooledIndexer.__name__ == "Glm5NextPooledIndexer",
            "pooler import",
        )
        require(torch.cuda.is_available(), "CUDA is unavailable")
        major, _ = torch.cuda.get_device_capability()
        require(major == 12, f"B12X requires SM12x, got SM{major}")
        require(sparse_mla.is_supported(), "B12X sparse MLA device API unavailable")
        require(dsa_indexer.is_supported(), "B12X DSA indexer device API unavailable")


def verify_offline_kernel_config() -> None:
    import vllm.platforms as vllm_platforms

    if not vllm_platforms.current_platform.device_type:
        # BuildKit intentionally exposes no GPU/NVML device. The image target is
        # pinned to CUDA, so provide its device type while constructing CLI
        # defaults without importing libcuda; actual CUDA availability and
        # capability are checked separately.
        vllm_platforms.current_platform.device_type = "cuda"
    require(
        vllm_platforms.current_platform.device_type == "cuda",
        "offline vLLM platform is not CUDA",
    )

    from vllm.config import CompilationConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import make_arg_parser
    from vllm.model_executor.kernels.linear.scaled_mm.b12x import (
        B12xFp8BlockScaledMMKernel,
        B12xTensorFP8ScaledMMLinearKernel,
    )
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    graphs = CompilationConfig(cudagraph_mode="FULL")
    require(
        graphs.cudagraph_mode == CUDAGraphMode.FULL,
        "FULL CUDA graph config did not construct",
    )
    require(
        B12xFp8BlockScaledMMKernel.__name__ == "B12xFp8BlockScaledMMKernel",
        "B12X block-FP8 linear kernel missing",
    )
    require(
        B12xTensorFP8ScaledMMLinearKernel.__name__
        == "B12xTensorFP8ScaledMMLinearKernel",
        "B12X tensor-FP8 linear kernel missing",
    )
    b12x_root = Path(importlib.import_module("b12x").__file__).resolve().parent
    flashinfer_root = (
        Path(importlib.import_module("flashinfer").__file__).resolve().parent
    )
    # Both wheels are py3-none-any: b12x and FlashInfer JIT-compile their SM120
    # kernels through the CuTe DSL on first use, so neither ships an ahead-of-time
    # extension. Pin the JIT toolchain and the sources it compiles from instead.
    require(
        importlib.metadata.version("nvidia-cutlass-dsl") == CUTLASS_VERSION,
        "CuTe DSL JIT backend does not match the pinned CUTLASS",
    )
    require(
        (b12x_root / "_lib" / "compiler.py").is_file(),
        "B12X CuTe kernel compiler missing",
    )
    require(
        (flashinfer_root / "jit" / "core.py").is_file(),
        "FlashInfer JIT compiler missing",
    )
    for payload in ("csrc", "include", "cutlass"):
        require(
            (flashinfer_root / "data" / payload).is_dir(),
            f"FlashInfer JIT sources missing: data/{payload}",
        )
    vllm_root = Path(importlib.import_module("vllm").__file__).resolve().parent
    compiled = {path.name for path in vllm_root.iterdir() if path.name.endswith(".so")}
    for name in (
        "_C_stable_libtorch.abi3.so",
        "_moe_C_stable_libtorch.abi3.so",
        "_flashkda_C.abi3.so",
    ):
        require(name in compiled, f"vLLM compiled extension missing: {name}")

    env = os.environ.copy()
    env["GLM53_RUNTIME_PROFILE"] = "official-fp8-mtp3-performance"
    env["B12X_PCIE_ALLREDUCE"] = "0"
    rendered = subprocess.check_output(
        [str(LAUNCHER), "--render-argv"],
        env=env,
        text=True,
    )
    argv = shlex.split(rendered.splitlines()[0])
    require(argv[:2] == ["vllm", "serve"], "launcher did not render vllm serve")
    parser = make_arg_parser(FlexibleArgumentParser())
    parsed = parser.parse_args(argv[2:])
    require(parsed.model_tag == argv[2], "serve parser lost the model argument")
    engine = AsyncEngineArgs.from_cli_args(parsed)
    require(engine.tensor_parallel_size == 4, "TP4 was not consumed")
    require(engine.decode_context_parallel_size == 4, "DCP4 was not consumed")
    require(engine.cp_kv_cache_interleave_size == 4, "C4 interleave was not consumed")
    require(engine.max_model_len == 1048576, "exact 1M was not consumed")
    require(engine.max_num_seqs == 8, "max_num_seqs was not consumed")
    require(engine.max_num_batched_tokens == 8192, "8192 batch was not consumed")
    require(engine.enable_prefix_caching is True, "prefix caching was not consumed")
    require("humming" in str(engine.moe_backend).lower(), "target MoE was not consumed")
    require("b12x" in str(engine.linear_backend).lower(), "linear backend was not consumed")
    require(
        engine.compilation_config.cudagraph_mode == CUDAGraphMode.FULL,
        "FULL graphs were not consumed",
    )
    spec = engine.speculative_config or {}
    require(spec.get("num_speculative_tokens") == 3, "MTP3 was not consumed")
    require(str(spec.get("moe_backend")).lower() == "humming", "draft MoE was not consumed")
    require(
        str(spec.get("attention_backend")).upper() == "B12X",
        "draft attention was not consumed",
    )
    attention = getattr(parsed, "backend", engine.attention_backend)
    require(
        str(attention).split(".")[-1].upper() == "B12X"
        or attention is AttentionBackendEnum.B12X,
        "target attention backend was not consumed",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--skip-labels", action="store_true")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--skip-device-check", action="store_true")
    parser.add_argument(
        "--runtime-check",
        action="store_true",
        help="child mode of verify_runtime_isolated: run only the torch/vLLM checks",
    )
    args = parser.parse_args()
    if args.runtime_check:
        verify_runtime(skip_device_check=args.skip_device_check)
        print(RUNTIME_MARKER)
        return 0
    if not args.skip_labels:
        verify_labels(dict(item.split("=", 1) for item in args.label))
    verify_manifest(args.manifest)
    verify_sources(args.source_root)
    if not args.source_only:
        verify_runtime_isolated(skip_device_check=args.skip_device_check)
    print(
        "PASS amd64 CUDA13.3 torch2.13 B12X=attention+indexer "
        "GLM=C4+528+33 TP4/DCP4 APC=on weights=official-fp8 "
        "linear=B12X target+draft-MoE=Humming MTP3 graphs=FULL"
    )
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception as exc:
        traceback.print_exc()
        print(f"FAIL: {exc}", file=sys.stderr)
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Every verdict and its output are complete here. Leaving through os._exit
    # skips the weakref finalizers that run torch.library teardown, which this
    # pinned build cannot complete without raising UnicodeDecodeError.
    os._exit(exit_code)
