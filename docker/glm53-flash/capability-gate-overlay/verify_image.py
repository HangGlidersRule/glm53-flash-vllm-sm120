#!/usr/bin/env python3
"""GPU-free verification of the narrowly gated GLM-5.3 FULL capability."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import inspect
import os
import sysconfig
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

PHASE_C5_IMAGE_ID = (
    "sha256:882abf1800a68123b5a2e2c5165d9ef23af8ba58642246e86f07b5769f033aa7"
)
PHASE_D1_IMAGE_ID = (
    "sha256:3b1c21c43aef319006246331d28240bbe4d948f31cb6bc9d488af48a4516bc4f"
)
PHASE_D2_IMAGE_ID = (
    "sha256:c1b493f8e92a72ef03402dba83857891a8911359c15facf6b81bbf08321d1f3e"
)
PHASE_D3_IMAGE_ID = (
    "sha256:a555a8a5bfdcb3ecd6ce758fe6b3c12385d6ae33f77d8b30322f0a6e734ee4a1"
)
PHASE_D4_IMAGE_ID = (
    "sha256:52c119c315c4d130645b4da0fff969959258de27624202a701ee2cb01138d65c"
)
PHASE_D5_IMAGE_ID = (
    "sha256:1a0f2e8c3132e1309896ac5e918c4fe872bc0e6e4cf0c68359a646225e5df0b7"
)
PHASE_D6_IMAGE_ID = (
    "sha256:baf45181f4687bfbe4e9e0b1a3bbbe48706993f204534587f5e58f29c5f6cb43"
)
PHASE_D7_IMAGE_ID = (
    "sha256:aa76934b89cc336c4633296755b790a0276e2ee880d1ea93ff1126b1f5ddeb36"
)
PHASE_D8_IMAGE_ID = (
    "sha256:28c94a285bb8b97ba659f026a795d91b43b038907dd6c5b461485515412c9aa0"
)
PHASE_D9_IMAGE_ID = (
    "sha256:7edaa101d14a45f351ff79be73b8ce37120473c10755769d6db03d6c5ae1c11f"
)
SOURCE_ROOT = Path("/opt/glm53-src/vllm")
PATCH = Path("/usr/local/bin/patch-glm53-capability-gate")
GDN_RELATIVE = Path("vllm/v1/attention/backends/gdn_attn.py")
B12X_RELATIVE = Path("vllm/v1/attention/backends/mla/b12x_mla_sparse.py")
KDA_RELATIVE = Path(
    "vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py"
)
KDA_CHUNK_RELATIVE = Path(
    "vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk.py"
)
SPECULATOR_RELATIVE = Path(
    "vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py"
)
MODEL_RUNNER_RELATIVE = Path("vllm/v1/worker/gpu/model_runner.py")
CUDAGRAPH_UTILS_RELATIVE = Path("vllm/v1/worker/gpu/cudagraph_utils.py")
DP_UTILS_RELATIVE = Path("vllm/v1/worker/gpu/dp_utils.py")
SELECTOR_RELATIVE = Path("vllm/models/glm5next/nvidia/pooled_indexer.py")
RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
GDN_MARKER = "fixed-address-gdn-metadata-v1"
SELECTOR_MARKER = "fixed-address-vectorized-pooled-selector-v1"
KDA_MARKER = "full-graph-kda-capacity-v1"
KDA_CHUNK_MARKER = "precomputed-kda-chunks-v1"
RUNNER_MARKERS = (
    "GLM53_CUDAGRAPH_DISPATCH",
    "compute_iteration_details(scheduler_output)",
    "force_uniform_decode=force_uniform_decode",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_patcher():
    loader = importlib.machinery.SourceFileLoader("glm53_capability_gate", str(PATCH))
    spec = importlib.util.spec_from_loader("glm53_capability_gate", loader)
    require(spec is not None and spec.loader is not None, "patcher loader is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(
    *,
    model_type: str = "glm5_next",
    backend: str = "B12X",
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 8192,
    max_cudagraph_capture_size: int = 32,
    num_speculative_tokens: int | None = 3,
):
    hf_config = SimpleNamespace(
        model_type=model_type,
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        v_head_dim=256,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        index_kpool=4,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf_config),
        attention_config=SimpleNamespace(backend=SimpleNamespace(name=backend)),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            decode_context_parallel_size=4,
            cp_kv_cache_interleave_size=4,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        compilation_config=SimpleNamespace(
            max_cudagraph_capture_size=max_cudagraph_capture_size,
        ),
        speculative_config=(
            None
            if num_speculative_tokens is None
            else SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="glm5_next_mtp"),
                    architectures=["Glm5NextMTPModel"],
                ),
            )
        ),
    )


@contextmanager
def diagnostic_target_full(value: str | None):
    name = "GLM53_DIAGNOSTIC_TARGET_FULL"
    original = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


@contextmanager
def diagnostic_speculator_eager(value: str | None):
    name = "GLM53_DIAGNOSTIC_SPECULATOR_EAGER"
    original = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


@contextmanager
def diagnostic_full_trace(value: str | None):
    name = "GLM53_DIAGNOSTIC_FULL_TRACE"
    original = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


def verify_sources() -> None:
    patcher = load_patcher()
    installed_root = Path(sysconfig.get_paths()["purelib"])
    for relative, expected in (
        (GDN_RELATIVE, patcher.GDN_AFTER_SHA256),
        (B12X_RELATIVE, patcher.B12X_AFTER_SHA256),
        (KDA_RELATIVE, patcher.KDA_AFTER_SHA256),
        (KDA_CHUNK_RELATIVE, patcher.KDA_CHUNK_AFTER_SHA256),
        (SPECULATOR_RELATIVE, patcher.SPECULATOR_AFTER_SHA256),
        (MODEL_RUNNER_RELATIVE, patcher.MODEL_RUNNER_AFTER_SHA256),
        (CUDAGRAPH_UTILS_RELATIVE, patcher.CUDAGRAPH_UTILS_AFTER_SHA256),
        (DP_UTILS_RELATIVE, patcher.DP_UTILS_AFTER_SHA256),
    ):
        source = SOURCE_ROOT / relative
        installed = installed_root / relative
        require(source.read_bytes() == installed.read_bytes(), f"source drift: {relative}")
        require(
            hashlib.sha256(source.read_bytes()).hexdigest() == expected,
            f"patched source digest mismatch: {relative}",
        )
    gdn = (SOURCE_ROOT / GDN_RELATIVE).read_text()
    b12x = (SOURCE_ROOT / B12X_RELATIVE).read_text()
    kda = (SOURCE_ROOT / KDA_RELATIVE).read_text()
    kda_chunk = (SOURCE_ROOT / KDA_CHUNK_RELATIVE).read_text()
    selector = (SOURCE_ROOT / SELECTOR_RELATIVE).read_text()
    runner = (SOURCE_ROOT / RUNNER_RELATIVE).read_text()
    speculator = (SOURCE_ROOT / SPECULATOR_RELATIVE).read_text()
    model_runner = (SOURCE_ROOT / MODEL_RUNNER_RELATIVE).read_text()
    cudagraph_utils = (SOURCE_ROOT / CUDAGRAPH_UTILS_RELATIVE).read_text()
    dp_utils = (SOURCE_ROOT / DP_UTILS_RELATIVE).read_text()
    for marker in patcher.GDN_REQUIRED_SOURCE_MARKERS:
        require(marker in gdn, f"GDN source marker is missing: {marker}")
    require(
        "torch.diff(m.query_start_loc, out=num_accepted_tokens)" in gdn,
        "GDN capture contract does not use fixed-arena accepted-token storage",
    )
    for marker in patcher.SELECTOR_REQUIRED_SOURCE_MARKERS:
        require(marker in selector, f"selector source marker is missing: {marker}")
    require(
        patcher.RUNNER_REQUIRED_SOURCE_MARKERS == RUNNER_MARKERS,
        "patcher and verifier prefill-guard markers disagree",
    )
    for marker in RUNNER_MARKERS:
        require(marker in runner, f"prefill guard marker is missing: {marker}")
    require(
        patcher.GDN_MARKER == GDN_MARKER
        and patcher.SELECTOR_MARKER == SELECTOR_MARKER
        and GDN_MARKER in gdn
        and SELECTOR_MARKER in b12x,
        "capability source markers are missing",
    )
    require(KDA_MARKER in kda, "KDA capacity source marker is missing")
    require(
        KDA_CHUNK_MARKER in kda_chunk,
        "precomputed KDA chunk source marker is missing",
    )
    for marker in (
        "GLM53_DIAGNOSTIC_SPECULATOR_EAGER",
        "_is_glm53_diagnostic_speculator_eager",
        "self.prefill_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE",
        "self.decode_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE",
        "speculator CUDA graph capture disabled",
        "dispatch_cg_and_sync_dp(\n            self.prefill_cudagraph_manager",
        "dispatch_cg_and_sync_dp(\n            self.decode_cudagraph_manager",
        "cudagraph_runtime_mode=prefill_batch_desc.cg_mode",
        "cudagraph_runtime_mode=batch_desc.cg_mode",
        "before_eager_speculator_prefill",
        "after_eager_speculator_prefill",
        "D7_SYNC_OK",
    ):
        require(marker in speculator, f"speculator eager marker is missing: {marker}")
    for marker in (
        "GLM53_DIAGNOSTIC_FULL_TRACE",
        "D7_TARGET_REPLAY",
        "D7_GDN_TENSOR",
        "D7_SELECTOR_TENSOR",
        "before_target_graph_replay",
        "after_target_graph_replay",
        "before_target_metadata_dump",
        "after_target_metadata_dump",
        "after_target_hidden_state_extraction",
        "_glm53_diagnostic_tensor_summary",
        "_glm53_diagnostic_capture_snapshot",
        "_glm53_diagnostic_compare_replay",
        "D8_CAPTURE",
        "D8_MISMATCH",
        "D8_MATCH",
    ):
        require(marker in model_runner, f"D7 target trace marker is missing: {marker}")
    for marker in (
        "diagnostic_capture_hook",
        "diagnostic_sync_hook",
        "before_target_graph_capture",
        "after_target_graph_capture",
        "class TargetExecutionBranch(Enum)",
        "target_execution_branch: TargetExecutionBranch",
        "full_graph_execution_branches_compatible",
        "branch_specialized=self._branch_specialized_full_graphs",
        "input_batch.is_prefilling_np.fill(True)",
    ):
        require(marker in cudagraph_utils, f"D9 graph marker is missing: {marker}")
    for marker in (
        "TargetExecutionBranch",
        "target_execution_branch=target_execution_branch",
    ):
        require(marker in dp_utils, f"D9 DP dispatch marker is missing: {marker}")
    require(
        "model_output = model(**model_inputs)" in cudagraph_utils,
        "D8 instrumentation changed target model execution",
    )
    replay_start = model_runner.rindex("_glm53_diagnostic_log_replay(")
    replay = model_runner[
        replay_start : model_runner.index("        else:", replay_start)
    ]
    before_sync = replay.index('_glm53_diagnostic_sync("before_target_graph_replay")')
    graph_replay = replay.index("self.cudagraph_manager.run_fullgraph(batch_desc)")
    after_sync = replay.index('_glm53_diagnostic_sync("after_target_graph_replay")')
    pre_forward = replay.index("self.kv_connector.pre_forward(scheduler_output)")
    require(
        pre_forward < before_sync < graph_replay < after_sync,
        "D7 target replay synchronization does not bracket run_fullgraph",
    )
    require(
        (
            '_glm53_diagnostic_sync("before_target_graph_replay")\n'
            "            model_output = "
            "self.cudagraph_manager.run_fullgraph(batch_desc)"
        )
        in replay,
        "D7 before-replay sync is not immediately adjacent to run_fullgraph",
    )
    require(
        "max_tokens = max(max_decode_tokens, max_cudagraph_tokens)" in kda,
        "KDA buffers are not sized from full-graph capture capacity",
    )
    for marker in (
        "_b12x_kda_max_live_seqs",
        "_b12x_kda_plan_max_seqs",
        "max_seqs=self._b12x_kda_plan_max_seqs",
        "num_requests > self._b12x_kda_max_live_seqs",
        "_b12x_kda_state_indices.fill_",
        "_b12x_kda_null_state_index",
    ):
        require(marker in kda, f"KDA plan/live capacity marker is missing: {marker}")
    prefill_call = kda[
        kda.index(") = chunk_kda_with_fused_gate(") :
        kda.index("# Init cache")
    ]
    for marker in (
        "cu_seqlens=prefill_query_start_loc",
        "chunk_indices=m.chunk_indices",
        "chunk_offsets=m.chunk_offsets",
    ):
        require(marker in prefill_call, f"Kimi prefill metadata is missing: {marker}")
    fused_forward = kda_chunk[
        kda_chunk.index("def chunk_kda_with_fused_gate_fwd(") :
        kda_chunk.index("\ndef chunk_kda(", kda_chunk.index("def chunk_kda_with_fused_gate_fwd("))
    ]
    require(
        "if chunk_indices is None and cu_seqlens is not None:" in fused_forward,
        "fused KDA does not preserve supplied chunk indices",
    )
    for forbidden in (".tolist()", ".cpu()"):
        require(
            forbidden not in fused_forward,
            f"capture-unsafe operation remains in fused KDA: {forbidden}",
        )
    require(
        fused_forward.count("chunk_indices=chunk_indices") >= 2,
        "fused gate and cumulative KDA do not share precomputed chunk indices",
    )
    cumulative = kda_chunk[
        kda_chunk.index("def _chunk_kda_fwd_with_cumulative_g(") :
        kda_chunk.index("\ndef chunk_kda_fwd(")
    ]
    for operation in (
        "chunk_kda_fwd_intra(",
        "recompute_w_u_fwd(",
        "chunk_gated_delta_rule_fwd_h(",
        "chunk_gla_fwd_o_gk(",
    ):
        require(operation in cumulative, f"KDA downstream operation is missing: {operation}")
    require(
        cumulative.count("chunk_indices=chunk_indices") == 4,
        "KDA downstream operations do not all receive the same chunk index tensor",
    )
    require(
        cumulative.count("chunk_offsets=chunk_offsets") == 1,
        "delta-H does not receive the precomputed chunk offsets",
    )
    require(
        os.environ.get("GLM53_CAPABILITY_GATE_BASE_IMAGE_ID") == PHASE_C5_IMAGE_ID,
        "Phase C.5 source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_KDA_CAPACITY_BASE_IMAGE_ID") == PHASE_D1_IMAGE_ID,
        "Phase D1 KDA source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_KDA_PLAN_CAPACITY_BASE_IMAGE_ID") == PHASE_D2_IMAGE_ID,
        "Phase D2 KDA source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_DIAGNOSTIC_GATE_BASE_IMAGE_ID") == PHASE_D3_IMAGE_ID,
        "Phase D3 diagnostic gate source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_PRECOMPUTED_KDA_BASE_IMAGE_ID") == PHASE_D4_IMAGE_ID,
        "Phase D4 precomputed-KDA source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_SPECULATOR_EAGER_BASE_IMAGE_ID") == PHASE_D5_IMAGE_ID,
        "Phase D5 speculator-eager source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_FULL_TRACE_BASE_IMAGE_ID") == PHASE_D6_IMAGE_ID,
        "Phase D6 full-trace source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_CAPTURE_REPLAY_CONTRACT_BASE_IMAGE_ID")
        == PHASE_D7_IMAGE_ID,
        "Phase D7 capture/replay source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_BRANCH_SPECIALIZED_GRAPH_BASE_IMAGE_ID")
        == PHASE_D8_IMAGE_ID,
        "Phase D8 branch-specialized source image provenance is missing",
    )
    require(
        os.environ.get("GLM53_LMCACHE_ALIGNMENT_ABI_BASE_IMAGE_ID")
        == PHASE_D9_IMAGE_ID,
        "Phase D9 LMCache alignment ABI source image provenance is missing",
    )


def verify_lmcache_alignment_abi() -> None:
    from lmcache.integration.vllm.dcp_layout import (
        get_group_tokens_per_block,
        get_lmcache_model_name,
        get_lmcache_scheduler_block_size,
        validate_mamba_step_alignment,
    )
    from lmcache.integration.vllm.lmcache_mp_connector import (
        validate_mamba_step_alignment as connector_validate_mamba_step_alignment,
    )

    class AttentionSpec:
        def __init__(self, block_size):
            self.block_size = block_size

    class FullAttentionSpec(AttentionSpec):
        pass

    class MambaSpec:
        def __init__(self, block_size):
            self.block_size = block_size

    def geometry_config(max_batched):
        return SimpleNamespace(
            model_config=SimpleNamespace(model="org/glm-5.3-flash"),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=4,
                cp_kv_cache_interleave_size=4,
            ),
            cache_config=SimpleNamespace(
                block_size=256,
                mamba_cache_mode="align",
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
        )

    kv_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=FullAttentionSpec(2304)),
            SimpleNamespace(kv_cache_spec=MambaSpec(2304)),
        ]
    )
    signature = inspect.signature(connector_validate_mamba_step_alignment)
    require(
        connector_validate_mamba_step_alignment is validate_mamba_step_alignment,
        "connector shadows the authoritative DCP geometry validator",
    )
    require(
        list(signature.parameters) == ["vllm_config", "kv_cache_config"]
        and signature.parameters["kv_cache_config"].default is None,
        f"wrong connector Mamba alignment ABI: {signature}",
    )
    connector_validate_mamba_step_alignment(geometry_config(256))
    try:
        connector_validate_mamba_step_alignment(geometry_config(2048), kv_config)
    except ValueError as exc:
        require("block_size=2304" in str(exc), f"wrong Mamba error: {exc}")
    else:
        raise RuntimeError("connector alignment used CLI block 256 instead of 2304")
    connector_validate_mamba_step_alignment(geometry_config(2304), kv_config)

    spans = get_group_tokens_per_block(geometry_config(2304), kv_config)
    require(spans == [9216, 2304], f"wrong connector group spans: {spans}")
    require(
        get_lmcache_scheduler_block_size(geometry_config(2304), kv_config) == 9216,
        "wrong common LMCache chunk span",
    )
    require(
        get_lmcache_model_name(geometry_config(2304)).endswith(
            "##lmcache-dcp-layout-v1-d4-interleave4"
        ),
        "DCP cache namespace behavior drifted",
    )


def verify_pointer_stability() -> None:
    from vllm.models.glm5next.nvidia import pooled_indexer
    from vllm.v1.attention.backends import gdn_attn

    gdn = gdn_attn._PersistentGDNMetadataArena(
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        num_spec=3,
        device=torch.device("cpu"),
    )
    selector = pooled_indexer._PersistentPooledSelectorArena(
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        pool_table_width=64,
        device=torch.device("cpu"),
    )
    tensors = (
        gdn.query_start_loc,
        gdn.state_indices,
        gdn.chunk_indices,
        gdn.batch_ptr,
        selector.request_block_table,
        selector.token_block_table,
        selector.pool_scores,
        selector.row_request_ids,
    )
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    for query_lens, num_decodes in (([1], 1), ([3], 0), ([1, 31], 1)):
        lens = torch.tensor(query_lens, dtype=torch.int32)
        starts = torch.empty(len(query_lens) + 1, dtype=torch.int32)
        starts[0] = 0
        torch.cumsum(lens, dim=0, out=starts[1:])
        row_ids = torch.repeat_interleave(
            torch.arange(len(query_lens), dtype=torch.int32),
            lens.to(dtype=torch.long),
        )
        gdn.stage(gdn.query_start_loc, starts)
        gdn.stage(gdn.seq_lens, lens)
        selector.stage_replay_metadata(
            query_start_loc=starts,
            req_id_per_token=row_ids,
            num_reqs=len(query_lens),
            num_decodes=num_decodes,
            live_rows=int(row_ids.numel()),
        )
        require(
            pointers == tuple(tensor.data_ptr() for tensor in tensors),
            f"persistent metadata data_ptr changed for shape {query_lens}",
        )


def verify_runtime_capability() -> None:
    from vllm.config import CUDAGraphMode, CompilationConfig
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn
    from vllm.v1.attention.backends.mla import b12x_mla_sparse

    patcher = load_patcher()
    gdn_spec = SimpleNamespace(block_size=2304)
    b12x_spec = SimpleNamespace(
        block_size=2304,
        head_size=512,
        model_version="glm5_next",
    )
    def supports_and_resolves(candidate):
        gdn_support = gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(
            candidate, gdn_spec
        )
        b12x_support = (
            b12x_mla_sparse.B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support(
                candidate, b12x_spec
            )
        )
        requested = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL,
            use_inductor_graph_partition=True,
        )
        effective = requested.resolve_cudagraph_mode_and_sizes(
            min(gdn_support, b12x_support, key=lambda value: value.value),
            "GLM53CapabilityGate",
            uniform_decode_query_len=4,
            tensor_parallel_size=4,
            max_num_reqs=8,
            is_profiling=True,
        )
        return gdn_support, b12x_support, effective

    no_mtp = config(num_speculative_tokens=None)
    with diagnostic_target_full(None):
        require(
            not patcher.is_glm53_full_graph_path(no_mtp),
            "default no-MTP path unexpectedly passed the diagnostic gate",
        )
        default_no_mtp = supports_and_resolves(no_mtp)
    require(
        default_no_mtp
        == (
            backend.AttentionCGSupport.UNIFORM_BATCH,
            backend.AttentionCGSupport.UNIFORM_BATCH,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ),
        f"default no-MTP resolution drifted: {default_no_mtp}",
    )

    with diagnostic_target_full("1"):
        diagnostic_no_mtp = supports_and_resolves(no_mtp)
    require(
        diagnostic_no_mtp
        == (
            backend.AttentionCGSupport.ALWAYS,
            backend.AttentionCGSupport.ALWAYS,
            CUDAGraphMode.FULL,
        ),
        f"diagnostic no-MTP resolution drifted: {diagnostic_no_mtp}",
    )

    eligible = config()
    with diagnostic_target_full(None):
        require(patcher.is_glm53_full_graph_path(eligible), "exact GLM gate rejected")
        patcher.require_glm53_arena_capacity(eligible)
        default_mtp3 = supports_and_resolves(eligible)
    require(
        default_mtp3
        == (
            backend.AttentionCGSupport.ALWAYS,
            backend.AttentionCGSupport.ALWAYS,
            CUDAGraphMode.FULL,
        ),
        f"default MTP3 resolution drifted: {default_mtp3}",
    )

    with diagnostic_target_full("true"):
        require(
            not patcher.is_glm53_full_graph_path(no_mtp),
            "invalid diagnostic env value passed the gate",
        )

    non_glm = config(model_type="deepseek_v3")
    non_b12x = config(backend="FLASH_ATTN")
    for ineligible in (non_glm, non_b12x):
        require(
            gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(
                ineligible, gdn_spec
            )
            is backend.AttentionCGSupport.UNIFORM_BATCH,
            "ineligible GDN path did not fail closed",
        )
        require(
            b12x_mla_sparse.B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support(
                ineligible, b12x_spec
            )
            is backend.AttentionCGSupport.UNIFORM_BATCH,
            "ineligible B12X path did not fail closed",
        )
    try:
        patcher.require_glm53_arena_capacity(config(max_num_seqs=9))
    except ValueError:
        pass
    else:
        raise RuntimeError("oversized scheduler maxima passed the capability gate")


def verify_gdn_capture_contract() -> None:
    from vllm.v1.attention.backends import gdn_attn

    def metadata(
        num_reqs: int,
        num_tokens: int,
        query_start_loc: list[int] | None = None,
        *,
        prefill: bool = False,
    ):
        return SimpleNamespace(
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            is_prefilling=torch.full((num_reqs,), prefill, dtype=torch.bool),
            query_start_loc=(
                torch.tensor(query_start_loc, dtype=torch.int32)
                if query_start_loc is not None
                else torch.linspace(
                    0,
                    num_tokens,
                    steps=num_reqs + 1,
                    dtype=torch.int32,
                )
            ),
        )

    builder = object.__new__(gdn_attn.GDNAttentionMetadataBuilder)
    builder.vllm_config = config(
        max_num_seqs=4,
        max_num_batched_tokens=4096,
    )
    builder.decode_cudagraph_max_bs = 16
    builder.arena = gdn_attn._PersistentGDNMetadataArena(
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        num_spec=3,
        device=torch.device("cpu"),
    )
    build_calls = []
    builder.build = lambda *args: build_calls.append(args) or args[1]

    decode = metadata(4, 4)
    mixed = metadata(4, 32, [0, 1, 9, 17, 32])
    prefill = metadata(4, 20, [0, 5, 10, 15, 20], prefill=True)
    require(
        builder.build_for_cudagraph_capture(decode) is decode,
        "GLM decode capture shape 4/4 was rejected",
    )
    require(
        builder.build_for_cudagraph_capture(mixed) is mixed,
        "GLM MTP3 mixed capture shape 4/32 was rejected",
    )
    require(
        builder.build_for_cudagraph_capture(prefill) is prefill,
        "GLM PREFILL capture shape 4/20 was rejected",
    )
    require(len(build_calls) == 3, "GLM capture did not delegate to build")
    require(
        build_calls[-1][2:] == (None, None),
        "GLM PREFILL capture populated speculative dummy metadata",
    )
    builder.build_for_cudagraph_capture(metadata(4, 4096))

    for oversized, capacity in (
        (metadata(5, 32), "request capacity"),
        (metadata(4, 4097), "token capacity"),
    ):
        try:
            builder.build_for_cudagraph_capture(oversized)
        except ValueError as exc:
            require(capacity in str(exc), f"unexpected capacity error: {exc}")
        else:
            raise RuntimeError(f"oversized capture passed {capacity}")

    builder.vllm_config = config(
        model_type="deepseek_v3",
        max_num_seqs=4,
        max_num_batched_tokens=4096,
    )
    try:
        builder.build_for_cudagraph_capture(metadata(4, 32))
    except AssertionError as exc:
        require("decode-only" in str(exc), "legacy capture assertion drifted")
    else:
        raise RuntimeError("non-GLM capture bypassed the decode-only assertion")


def verify_kda_capture_capacity() -> None:
    from vllm.model_executor.layers.mamba.gdn import kimi_gdn_linear_attn as kimi_gdn

    exact = config(max_num_seqs=4, max_num_batched_tokens=4096)
    max_live_seqs = exact.scheduler_config.max_num_seqs
    max_decode_tokens = exact.scheduler_config.max_num_seqs * (
        exact.speculative_config.num_speculative_tokens + 1
    )
    state_index_columns = exact.speculative_config.num_speculative_tokens + 1
    max_cudagraph_tokens = exact.compilation_config.max_cudagraph_capture_size
    max_tokens = max(max_decode_tokens, max_cudagraph_tokens)
    require(max_tokens >= 32, f"exact gated KDA capacity is only {max_tokens}")
    plan_max_seqs = (max_tokens + state_index_columns - 1) // state_index_columns
    plan_max_seqs = max(max_live_seqs, plan_max_seqs)
    require(
        (max_tokens, plan_max_seqs, max_live_seqs, state_index_columns)
        == (32, 8, 4, 4),
        "exact KDA capacity tuple is not tokens32/plan8/live4/columns4",
    )

    class Plan:
        def __init__(self, caps=None):
            self.caps = caps

        @staticmethod
        def shapes_and_dtypes():
            return (((1,), torch.uint8),)

    class Workspace:
        @staticmethod
        def get_simultaneous(*_specs):
            return [torch.empty(1, dtype=torch.uint8)]

    class Api:
        plans = []
        bindings = []

        class Caps:
            def __init__(self, **kwargs):
                if kwargs["max_tokens"] > (
                    kwargs["max_seqs"] * kwargs["state_index_columns"]
                ):
                    raise ValueError(
                        "max_tokens must fit max_seqs * state_index_columns, got "
                        f"{kwargs['max_tokens']} > {kwargs['max_seqs']} * "
                        f"{kwargs['state_index_columns']}"
                    )
                self.__dict__.update(kwargs)

        @classmethod
        def plan(cls, caps):
            cls.plans.append(caps)
            return Plan(caps)

        @staticmethod
        def bind_kda(_plan, **kwargs):
            Api.bindings.append(kwargs)
            return kwargs

        @staticmethod
        def run_kda(_binding, **_kwargs):
            return None

    layer = object.__new__(kimi_gdn.KimiGatedDeltaNetAttention)
    values = {
        "_b12x_kda_plan": Plan(),
        "_b12x_kda_api": Api(),
        "_b12x_kda_max_tokens": max_tokens,
        "_b12x_kda_max_live_seqs": max_live_seqs,
        "_b12x_kda_plan_max_seqs": plan_max_seqs,
        "_b12x_kda_state_index_columns": state_index_columns,
        "_b12x_kda_null_state_index": -1,
        "_b12x_kda_mixed_qkv": torch.empty(max_tokens, 1),
        "_b12x_kda_raw_g": torch.empty(max_tokens, 1, 1),
        "_b12x_kda_raw_beta": torch.empty(max_tokens, 1),
        "_b12x_kda_z": torch.empty(max_tokens, 1, 1),
        "_b12x_kda_output": torch.empty(max_tokens, 1, 1),
        "_b12x_kda_query_start_loc": torch.zeros(
            plan_max_seqs + 1, dtype=torch.int32
        ),
        "_b12x_kda_num_accepted_tokens": torch.ones(
            plan_max_seqs, dtype=torch.int32
        ),
        "_b12x_kda_state_indices": torch.full(
            (plan_max_seqs, state_index_columns), -1, dtype=torch.int32
        ),
        "_b12x_kda_num_seqs": torch.zeros(1, dtype=torch.int32),
        "_b12x_kda_num_tokens": torch.zeros(1, dtype=torch.int32),
        "model_config": SimpleNamespace(dtype=torch.bfloat16),
        "get_state_dtype": lambda: (torch.float32, torch.float32),
        "A_log": torch.empty(1),
        "dt_bias": torch.empty(1),
        "local_num_heads": 1,
        "head_dim": 1,
        "o_norm": SimpleNamespace(weight=torch.empty(1), eps=1e-5),
        "kv_cache": [None, torch.empty(1)],
        "gate_lower_bound": 0.0,
    }
    for name, value in values.items():
        object.__setattr__(layer, name, value)

    original_platform = kimi_gdn.current_platform
    kimi_gdn.current_platform = SimpleNamespace(current_device=lambda: "cuda:0")
    try:
        provisional = layer._make_b12x_kda_plan(max_state_slots=1)
        bound = layer._make_b12x_kda_plan(max_state_slots=64)
    finally:
        kimi_gdn.current_platform = original_platform
    require(len(Api.plans) == 2, "provisional and post-KV-bind plans were not built")
    for name, plan in (("provisional", provisional), ("post-KV-bind", bound)):
        require(
            plan.caps.max_tokens == 32
            and plan.caps.max_seqs == 8
            and plan.caps.state_index_columns == 4
            and plan.caps.null_state_index == -1,
            f"{name} plan does not use tokens32/plan_seqs8/columns4/null=-1",
        )

    buffers = tuple(
        value
        for name, value in values.items()
        if name.startswith("_b12x_kda_") and isinstance(value, torch.Tensor)
    )
    pointers = tuple(tensor.data_ptr() for tensor in buffers)
    original_workspace_manager = kimi_gdn.current_workspace_manager
    kimi_gdn.current_workspace_manager = lambda: Workspace()
    try:
        for num_tokens, starts in (
            (4, [0, 1, 2, 3, 4]),
            (32, [0, 8, 16, 24, 32]),
        ):
            layer._run_b12x_kda_decode_post_conv(
                mixed_qkv=torch.empty(num_tokens, 1),
                raw_g=torch.empty(num_tokens, 1, 1),
                raw_beta=torch.empty(num_tokens, 1),
                z=torch.empty(num_tokens, 1, 1),
                output=torch.empty(num_tokens, 1, 1),
                state_indices=torch.zeros(4, 4, dtype=torch.int32),
                query_start_loc=torch.tensor(starts, dtype=torch.int32),
                num_accepted_tokens=torch.ones(4, dtype=torch.int32),
                num_requests=4,
            )
            require(
                pointers == tuple(tensor.data_ptr() for tensor in buffers),
                f"KDA replay buffer pointer changed for tokens={num_tokens}",
            )
            binding = Api.bindings[-1]
            require(
                tuple(binding["query_start_loc"].shape) == (9,)
                and tuple(binding["num_accepted_tokens"].shape) == (8,)
                and tuple(binding["state_indices"].shape) == (8, 4),
                "KDA binding does not expose eight plan rows",
            )
            require(
                bool((binding["state_indices"][4:8] == -1).all()),
                "padded KDA state rows are not null",
            )

        for kwargs, expected in (
            (
                dict(
                    mixed_qkv=torch.empty(33, 1),
                    raw_g=torch.empty(33, 1, 1),
                    raw_beta=torch.empty(33, 1),
                    z=torch.empty(33, 1, 1),
                    output=torch.empty(33, 1, 1),
                    state_indices=torch.zeros(4, 4, dtype=torch.int32),
                    query_start_loc=torch.tensor([0, 8, 16, 24, 33]),
                    num_accepted_tokens=torch.ones(4, dtype=torch.int32),
                    num_requests=4,
                ),
                "tokens=33/32, requests=4/4, state_columns=4/4",
            ),
            (
                dict(
                    mixed_qkv=torch.empty(5, 1),
                    raw_g=torch.empty(5, 1, 1),
                    raw_beta=torch.empty(5, 1),
                    z=torch.empty(5, 1, 1),
                    output=torch.empty(5, 1, 1),
                    state_indices=torch.zeros(5, 4, dtype=torch.int32),
                    query_start_loc=torch.tensor([0, 1, 2, 3, 4, 5]),
                    num_accepted_tokens=torch.ones(5, dtype=torch.int32),
                    num_requests=5,
                ),
                "tokens=5/32, requests=5/4, state_columns=4/4",
            ),
        ):
            try:
                layer._run_b12x_kda_decode_post_conv(**kwargs)
            except ValueError as exc:
                require(expected in str(exc), f"unexpected KDA capacity error: {exc}")
            else:
                raise RuntimeError("over-capacity KDA shape did not fail closed")
    finally:
        kimi_gdn.current_workspace_manager = original_workspace_manager


def verify_precomputed_kda_chunks() -> None:
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk as kda

    for name in (
        "chunk_kda_fwd",
        "chunk_kda_with_fused_gate_fwd",
        "chunk_kda",
        "chunk_kda_with_fused_gate",
    ):
        require(
            "chunk_indices" in inspect.signature(getattr(kda, name)).parameters,
            f"{name} does not accept explicit chunk_indices",
        )
    for name in (
        "_chunk_kda_fwd_with_cumulative_g",
        "chunk_kda_fwd",
        "chunk_kda_with_fused_gate_fwd",
        "chunk_kda",
        "chunk_kda_with_fused_gate",
    ):
        require(
            "chunk_offsets" in inspect.signature(getattr(kda, name)).parameters,
            f"{name} does not accept explicit chunk_offsets",
        )

    chunk_indices = torch.tensor([[0, 0]], dtype=torch.int32)
    chunk_offsets = torch.tensor([0], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32)
    calls: list[tuple[str, object]] = []
    original_prepare = kda.prepare_chunk_indices
    original_fused = kda.fused_kda_gate_chunk_cumsum
    original_cumulative = kda._chunk_kda_fwd_with_cumulative_g

    def prepare(*_args):
        calls.append(("prepare_chunk_indices", None))
        return chunk_indices

    def fused(*_args, **kwargs):
        calls.append(("fused_kda_gate_chunk_cumsum", kwargs["chunk_indices"]))
        return object(), object()

    def cumulative(**kwargs):
        calls.append(
            (
                "_chunk_kda_fwd_with_cumulative_g",
                kwargs["chunk_indices"],
                kwargs["chunk_offsets"],
            )
        )
        return object(), object()

    kda.prepare_chunk_indices = prepare
    kda.fused_kda_gate_chunk_cumsum = fused
    kda._chunk_kda_fwd_with_cumulative_g = cumulative
    tensor = torch.empty(1, 1, 1, 1)
    try:
        kda.chunk_kda_with_fused_gate(
            q=tensor,
            k=tensor,
            v=tensor,
            raw_g=tensor,
            raw_beta=tensor,
            A_log=tensor,
            g_bias=None,
            scale=1.0,
            initial_state=tensor,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        require(
            [call[0] for call in calls]
            == [
                "fused_kda_gate_chunk_cumsum",
                "_chunk_kda_fwd_with_cumulative_g",
            ],
            f"supplied KDA chunk index identity was not preserved: {calls}",
        )
        require(
            all(call[1] is chunk_indices for call in calls),
            "precomputed KDA chunk index tensor was replaced",
        )
        require(
            calls[-1][2] is chunk_offsets,
            "precomputed KDA chunk offset tensor was replaced",
        )

        calls.clear()
        kda.chunk_kda_with_fused_gate_fwd(
            q=tensor,
            k=tensor,
            v=tensor,
            raw_g=tensor,
            raw_beta=tensor,
            A_log=tensor,
            g_bias=None,
            scale=1.0,
            initial_state=tensor,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        require(
            [call[0] for call in calls]
            == [
                "prepare_chunk_indices",
                "fused_kda_gate_chunk_cumsum",
                "_chunk_kda_fwd_with_cumulative_g",
            ],
            f"legacy eager chunk preparation drifted: {calls}",
        )
    finally:
        kda.prepare_chunk_indices = original_prepare
        kda.fused_kda_gate_chunk_cumsum = original_fused
        kda._chunk_kda_fwd_with_cumulative_g = original_cumulative


def verify_speculator_eager_diagnostic() -> None:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator

    class ConcreteSpeculator(speculator.AutoRegressiveSpeculator):
        def load_draft_model(self, target_model, target_attn_layer_names):
            del target_attn_layer_names
            return target_model

    class Manager:
        captures = 0

        def __init__(
            self,
            _vllm_config,
            _device,
            cudagraph_mode,
            _decode_query_len=None,
            *,
            decode_query_len=None,
        ):
            del decode_query_len
            self.cudagraph_mode = cudagraph_mode
            self.use_breakable_cg = False

        def capture(self, *_args, **_kwargs):
            type(self).captures += 1

    def initialize(candidate, env_value):
        candidate.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        instance = object.__new__(ConcreteSpeculator)
        object.__setattr__(instance, "vllm_config", candidate)
        object.__setattr__(instance, "device", torch.device("cpu"))
        object.__setattr__(instance, "num_speculative_steps", 3)
        with diagnostic_speculator_eager(env_value):
            instance.init_cudagraph_manager(CUDAGraphMode.FULL)
        return instance

    original_manager = speculator.SpeculatorCudaGraphManager
    speculator.SpeculatorCudaGraphManager = Manager
    try:
        default = initialize(config(), None)
        require(
            (
                default.prefill_cudagraph_manager.cudagraph_mode,
                default.decode_cudagraph_manager.cudagraph_mode,
            )
            == (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY),
            "default-speculator=FULL/FULL_DECODE_ONLY contract drifted",
        )

        diagnostic = initialize(config(), "1")
        require(
            diagnostic.vllm_config.compilation_config.cudagraph_mode
            == CUDAGraphMode.FULL,
            "diagnostic changed the target compilation mode",
        )
        require(
            (
                diagnostic.prefill_cudagraph_manager.cudagraph_mode,
                diagnostic.decode_cudagraph_manager.cudagraph_mode,
            )
            == (CUDAGraphMode.NONE, CUDAGraphMode.NONE),
            "target=FULL speculator=NONE/NONE contract drifted",
        )
        before = Manager.captures
        diagnostic.capture()
        require(
            Manager.captures == before,
            "NONE/NONE speculator managers attempted CUDA graph capture",
        )

        invalid = initialize(config(), "true")
        require(
            (
                invalid.prefill_cudagraph_manager.cudagraph_mode,
                invalid.decode_cudagraph_manager.cudagraph_mode,
            )
            == (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY),
            "invalid-speculator-env=FULL/FULL_DECODE_ONLY contract drifted",
        )

        non_glm = initialize(config(model_type="deepseek_v3"), "1")
        require(
            (
                non_glm.prefill_cudagraph_manager.cudagraph_mode,
                non_glm.decode_cudagraph_manager.cudagraph_mode,
            )
            == (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY),
            "non-glm-speculator=FULL/FULL_DECODE_ONLY contract drifted",
        )
    finally:
        speculator.SpeculatorCudaGraphManager = original_manager


def verify_full_trace_diagnostic() -> None:
    from vllm.v1.worker.gpu import model_runner

    with diagnostic_full_trace(None):
        require(
            not model_runner._glm53_diagnostic_trace_enabled(),
            "D7 full trace enabled without opt-in",
        )
    with diagnostic_full_trace("true"):
        require(
            not model_runner._glm53_diagnostic_trace_enabled(),
            "invalid D7 full-trace value enabled instrumentation",
        )
    with diagnostic_full_trace("1"):
        require(
            model_runner._glm53_diagnostic_trace_enabled(),
            "exact D7 full-trace opt-in was rejected",
        )
        summary = model_runner._glm53_diagnostic_tensor_summary(
            "bounded", torch.arange(32, dtype=torch.int32)
        )
    require("capacity=32" in summary, "D7 tensor capacity is missing")
    require(
        "values=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]"
        in summary,
        "D7 tensor sample is not bounded to sixteen values",
    )
    require("16, 17" not in summary, "D7 tensor sample leaked past its bound")


def verify_branch_specialized_dispatch() -> None:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
        TargetExecutionBranch,
    )

    def desc(branch: TargetExecutionBranch) -> BatchExecutionDescriptor:
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=20,
            num_reqs=4,
            max_query_len=5 if branch is TargetExecutionBranch.PREFILL else None,
            target_execution_branch=branch,
        )

    prefill = desc(TargetExecutionBranch.PREFILL)
    spec_decode = desc(TargetExecutionBranch.SPEC_DECODE)
    require(prefill != spec_decode, "PREFILL and SPEC_DECODE graph keys alias")
    require(
        len({prefill, spec_decode}) == 2,
        "branch-specialized descriptors do not have distinct hashes",
    )

    manager = object.__new__(CudaGraphManager)
    manager._branch_specialized_full_graphs = True
    manager._graphs_captured = True
    manager._lora_dispatch_map = {}
    manager._max_lora_case = 0
    manager._candidates = {(20, 0): [prefill, spec_decode]}

    for branch, expected in (
        (TargetExecutionBranch.PREFILL, prefill),
        (TargetExecutionBranch.SPEC_DECODE, spec_decode),
    ):
        selected = manager.dispatch(
            4,
            20,
            None,
            0,
            max_query_len=5,
            target_execution_branch=branch,
        )
        require(selected == expected, f"{branch.name} selected the wrong FULL graph")

    missing = manager.dispatch(
        4,
        20,
        None,
        0,
        max_query_len=5,
        target_execution_branch=TargetExecutionBranch.DECODE,
    )
    require(
        missing.cg_mode is CUDAGraphMode.NONE,
        "missing DECODE branch graph did not fail closed",
    )

    legacy = object.__new__(CudaGraphManager)
    legacy._branch_specialized_full_graphs = False
    legacy._graphs_captured = True
    legacy._lora_dispatch_map = {}
    legacy._max_lora_case = 0
    unspecified = desc(TargetExecutionBranch.UNSPECIFIED)
    legacy._candidates = {(20, 0): [unspecified]}
    selected = legacy.dispatch(
        4,
        20,
        None,
        0,
        max_query_len=5,
        target_execution_branch=TargetExecutionBranch.PREFILL,
    )
    require(
        selected is unspecified,
        "default non-GLM UNSPECIFIED branch compatibility changed",
    )


def verify_capture_replay_contract() -> None:
    from vllm.v1.worker.gpu import model_runner
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    class GDNAttentionMetadata:
        num_prefills = 1
        num_prefill_tokens = 4
        num_decodes = 0
        num_decode_tokens = 0
        num_spec_decodes = 0
        num_spec_decode_tokens = 0
        num_actual_tokens = 4
        num_reqs = 1

        def __init__(self):
            self.query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
            self.seq_lens = torch.tensor([4], dtype=torch.int32)

    desc = BatchExecutionDescriptor(
        cg_mode=model_runner.CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=1,
        max_query_len=4,
    )
    metadata = GDNAttentionMetadata()
    input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    positions = torch.arange(4, dtype=torch.int64)
    state = {
        "batch_desc": desc,
        "attn_metadata": {"gdn": metadata},
        "model_inputs": {"input_ids": input_ids, "positions": positions},
        "slot_mappings": {},
        "num_reqs_actual": 1,
        "num_tokens_actual": 4,
        "max_query_len": 4,
        "uniform_token_count": None,
        "decode_query_len": 4,
        "has_prefill": True,
    }
    before = dict(model_runner._GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS)
    with diagnostic_full_trace(None):
        model_runner._glm53_diagnostic_capture_snapshot(**state, warmup=False)
        require(
            model_runner._glm53_diagnostic_compare_replay(**state),
            "D8 opt-out changed execution",
        )
    require(
        model_runner._GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS == before,
        "D8 opt-out stored capture state",
    )
    with diagnostic_full_trace("1"):
        model_runner._glm53_diagnostic_capture_snapshot(**state, warmup=True)
        require(
            desc not in model_runner._GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS,
            "D8 warmup was stored as recorded capture",
        )
        model_runner._glm53_diagnostic_capture_snapshot(**state, warmup=False)
        input_ids.copy_(torch.tensor([4, 3, 2, 1], dtype=torch.int32))
        require(
            model_runner._glm53_diagnostic_compare_replay(**state),
            "D8 rejected expected live input content changes",
        )
        metadata.num_prefills = 0
        require(
            not model_runner._glm53_diagnostic_compare_replay(**state),
            "D8 failed to detect scalar branch drift",
        )

        class GDNAttentionMetadata:
            num_prefills = 4
            num_prefill_tokens = 20
            num_decodes = 0
            num_decode_tokens = 0
            num_spec_decodes = 0
            num_spec_decode_tokens = 0
            num_actual_tokens = 20
            num_reqs = 4
            spec_query_start_loc = None
            spec_state_indices_tensor = None
            spec_sequence_masks = None
            spec_sequence_masks_cpu = None
            spec_token_indx = None

            def __init__(self):
                self.query_start_loc = torch.tensor(
                    [0, 5, 10, 15, 20], dtype=torch.int32
                )
                self.seq_lens = torch.tensor([5, 5, 5, 5], dtype=torch.int32)
                self.prefill_query_start_loc = self.query_start_loc
                self.prefill_state_indices = torch.tensor(
                    [3, 4, 5, 6], dtype=torch.int32
                )
                self.prefill_has_initial_state = torch.zeros(4, dtype=torch.bool)
                self.chunk_indices = torch.tensor(
                    [[0, 0], [1, 0], [2, 0], [3, 0]], dtype=torch.int32
                )
                self.chunk_offsets = torch.zeros(4, dtype=torch.int32)
                self.batch_ptr = torch.tensor(
                    [0, 1, 2, 3, 4], dtype=torch.int32
                )
                self.token_chunk_offset_ptr = torch.arange(20, dtype=torch.int32)

        from vllm.v1.worker.gpu.cudagraph_utils import TargetExecutionBranch

        exact_desc = BatchExecutionDescriptor(
            cg_mode=model_runner.CUDAGraphMode.FULL,
            num_tokens=20,
            num_reqs=4,
            max_query_len=5,
            target_execution_branch=TargetExecutionBranch.PREFILL,
        )
        exact_metadata = GDNAttentionMetadata()
        exact_state = {
            "batch_desc": exact_desc,
            "attn_metadata": {"gdn": exact_metadata},
            "model_inputs": {
                "input_ids": torch.zeros(20, dtype=torch.int32),
                "positions": torch.arange(20, dtype=torch.int64),
            },
            "slot_mappings": {},
            "num_reqs_actual": 4,
            "num_tokens_actual": 20,
            "max_query_len": 5,
            "uniform_token_count": None,
            "decode_query_len": 4,
            "has_prefill": True,
        }
        model_runner._glm53_diagnostic_capture_snapshot(
            **exact_state, warmup=False
        )
        require(
            model_runner._glm53_diagnostic_compare_replay(**exact_state),
            "exact 4-request/20-token PREFILL capture and replay contract drifted",
        )
        snapshot = model_runner._GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS[exact_desc]
        require(
            snapshot["branches"]["has_prefill"]
            and snapshot["branches"]["num_prefills"] == 4
            and snapshot["branches"]["num_prefill_tokens"] == 20
            and snapshot["branches"]["num_spec_decodes"] == 0
            and snapshot["branches"]["num_spec_decode_tokens"] == 0,
            "exact PREFILL branch scalars do not match",
        )
        tensors = snapshot["tensors"]
        for field in (
            "prefill_query_start_loc",
            "prefill_state_indices",
            "prefill_has_initial_state",
            "chunk_indices",
            "chunk_offsets",
            "batch_ptr",
            "token_chunk_offset_ptr",
        ):
            path = next((name for name in tensors if name.endswith("." + field)), None)
            require(path is not None, f"exact PREFILL tensor is missing: {field}")
            require(
                tensors[path]["data_ptr"] == getattr(exact_metadata, field).data_ptr(),
                f"exact PREFILL pointer drifted: {field}",
            )
        require(
            not any(
                any(
                    path.endswith("." + field)
                    for field in (
                        "spec_query_start_loc",
                        "spec_state_indices_tensor",
                        "spec_sequence_masks",
                        "spec_token_indx",
                    )
                )
                for path in tensors
            ),
            "exact PREFILL snapshot contains speculative tensors",
        )


def main() -> int:
    verify_sources()
    verify_lmcache_alignment_abi()
    verify_pointer_stability()
    verify_runtime_capability()
    verify_gdn_capture_contract()
    verify_kda_capture_capacity()
    verify_precomputed_kda_chunks()
    verify_speculator_eager_diagnostic()
    verify_full_trace_diagnostic()
    verify_branch_specialized_dispatch()
    verify_capture_replay_contract()
    print(
        "PASS GLM Phase D10: "
        "default-no-mtp=UNIFORM_BATCH/FULL_DECODE_ONLY "
        "diagnostic-no-mtp=ALWAYS/FULL default-mtp3=ALWAYS/FULL "
        "target=FULL speculator=NONE/NONE "
        "default-speculator=FULL/FULL_DECODE_ONLY "
        "invalid-speculator-env=FULL/FULL_DECODE_ONLY "
        "non-glm-speculator=FULL/FULL_DECODE_ONLY "
        "capture=4/32 KDA=max_tokens32 plan_seqs=8 live_seqs=4 columns=4 "
        "capacity=GDN4096 markers=GDN+selector+KDA "
        "prefill-guard=preserved precomputed-kda-chunks=verified "
        "full-trace=opt-in/bounded/synchronized "
        "capture-replay=exact-key/pointer-shape-scalar/semantic "
        "branch-keys=PREFILL/SPEC_DECODE/DECODE fail-closed=verified "
        "prefill-4x20=scalar/tensor-pointer-match "
        "connector-alignment-abi=one-arg/two-arg/resolved-2304"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
