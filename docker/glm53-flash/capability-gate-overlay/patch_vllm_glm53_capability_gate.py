#!/usr/bin/env python3
"""Install the fail-closed GLM-5.3 mixed-FULL capability gate."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from enum import Enum, auto
from pathlib import Path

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
GDN_BEFORE_SHA256 = "31a3e760bf086712862469917bd23355e04ec402b7dfb793ae8e5cb45d9b8276"
B12X_BEFORE_SHA256 = "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
KDA_BEFORE_SHA256 = "4e4def6f1cabde9f8e4fb587401decfa9d3a4ff448d1562158c33c4410617fed"
KDA_CHUNK_BEFORE_SHA256 = (
    "d5117277381f026cb9207bdd8adc698b274bc52a456b2262641498db35c94a35"
)
GDN_AFTER_SHA256 = "70eee05ebe0bd338bbed8aff409406fbec58e6a4937e523f54fc9e0e2960e3b6"
B12X_AFTER_SHA256 = "67cf00191bdabf8baa401e8094fdd01f43d25ada084d70ceb96589066d8cd73f"
KDA_AFTER_SHA256 = "3bcf1b36c6b6330f1af59898145f76bef3ae65aa1671ee91828f79410ce1ef22"
KDA_CHUNK_AFTER_SHA256 = (
    "94e2a0593156253281e6737c0c3583fc62529c866d27fd2910ff1ee01309d4da"
)
SPECULATOR_BEFORE_SHA256 = (
    "b4d7284792d590419cefd3640c93a7a1a6e6d4674cb20e1eb393999d7acbfaf6"
)
SPECULATOR_AFTER_SHA256 = (
    "08d5463d8a5cf5f2c4b3c2d8e27ef8b4a2732b91239fcbf3892cf7b12fbc3fa5"
)
MODEL_RUNNER_BEFORE_SHA256 = (
    "be17cf4c5629f3671d40f31a1f31005fb8806f7aad8a7c25e3a0e0679b1c97a3"
)
MODEL_RUNNER_AFTER_SHA256 = (
    "5f4e13d234c4a7713a40654416644933fa96efa9c2898b0f2530d7b8616a2059"
)
CUDAGRAPH_UTILS_BEFORE_SHA256 = (
    "a6bb8f0e7e97df6892bebfcce3c3a15f264c445f205141faa80da5c3abc58dbe"
)
CUDAGRAPH_UTILS_AFTER_SHA256 = (
    "760ddb4072b3442fa8b89101dc3b77c52bc966c104d17f99059055a173037108"
)
DP_UTILS_BEFORE_SHA256 = (
    "3c882f85109ba47e473953351d166c4377ceb995205e91cbf128ca5075775a5d"
)
DP_UTILS_AFTER_SHA256 = "8c39025c692bac30aa391b52149c6a300a6bf2da7c9170421dbfdad23890222c"

MAX_NUM_SEQS = 8
MAX_NUM_BATCHED_TOKENS = 32768
GDN_MARKER = "fixed-address-gdn-metadata-v1"
SELECTOR_MARKER = "fixed-address-vectorized-pooled-selector-v1"
KDA_MARKER = "full-graph-kda-capacity-v1"
KDA_CHUNK_MARKER = "precomputed-kda-chunks-v1"
DIAGNOSTIC_TARGET_FULL_ENV = "GLM53_DIAGNOSTIC_TARGET_FULL"
DIAGNOSTIC_SPECULATOR_EAGER_ENV = "GLM53_DIAGNOSTIC_SPECULATOR_EAGER"
DIAGNOSTIC_FULL_TRACE_ENV = "GLM53_DIAGNOSTIC_FULL_TRACE"

logger = logging.getLogger(__name__)
_diagnostic_target_full_logged = False


class TargetExecutionBranch(Enum):
    UNSPECIFIED = auto()
    PREFILL = auto()
    SPEC_DECODE = auto()
    DECODE = auto()


def derive_target_execution_branch(
    *,
    has_prefill: bool,
    has_spec_decode: bool,
) -> TargetExecutionBranch:
    if has_prefill:
        return TargetExecutionBranch.PREFILL
    if has_spec_decode:
        return TargetExecutionBranch.SPEC_DECODE
    return TargetExecutionBranch.DECODE


def full_graph_execution_branches_compatible(
    captured: TargetExecutionBranch,
    runtime: TargetExecutionBranch,
    *,
    branch_specialized: bool,
) -> bool:
    if not branch_specialized:
        return True
    return captured is not TargetExecutionBranch.UNSPECIFIED and captured is runtime

GDN_REQUIRED_SOURCE_MARKERS = (
    "_PersistentGDNMetadataArena",
    "self.arena.require_fits(",
    "self.arena.stage_causal_conv(",
    "def build_for_cudagraph_capture(",
)
SELECTOR_REQUIRED_SOURCE_MARKERS = (
    "_PersistentPooledSelectorArena",
    "arena.stage_replay_metadata(",
    "arena.token_block_table[:live_rows]",
)
RUNNER_REQUIRED_SOURCE_MARKERS = (
    "GLM53_CUDAGRAPH_DISPATCH",
    "compute_iteration_details(scheduler_output)",
    "force_uniform_decode=force_uniform_decode",
)

_GLM53_RECIPE = {
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "v_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "index_kpool": 4,
}


def _backend_name(backend: object | None) -> str | None:
    name = getattr(backend, "name", backend)
    return name.upper() if isinstance(name, str) else None


def is_glm53_full_graph_path(vllm_config: object | None) -> bool:
    """Return whether config selects the one audited mixed-FULL recipe."""
    if vllm_config is None:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_config, "model_type", None) not in {
        "glm5_next",
        "glm5_next_text",
    }:
        return False
    if any(
        getattr(hf_config, name, None) != value
        for name, value in _GLM53_RECIPE.items()
    ):
        return False
    attention_config = getattr(vllm_config, "attention_config", None)
    if _backend_name(getattr(attention_config, "backend", None)) != "B12X":
        return False
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if (
        getattr(parallel_config, "tensor_parallel_size", None) != 4
        or getattr(parallel_config, "decode_context_parallel_size", None) != 4
        or getattr(parallel_config, "cp_kv_cache_interleave_size", None) != 4
    ):
        return False
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if getattr(speculative_config, "num_speculative_tokens", None) == 3:
        return True
    if (
        speculative_config is not None
        or os.environ.get(DIAGNOSTIC_TARGET_FULL_ENV) != "1"
    ):
        return False
    global _diagnostic_target_full_logged
    if not _diagnostic_target_full_logged:
        logger.warning(
            "GLM53_DIAGNOSTIC_TARGET_FULL=1: enabling diagnostic target-only "
            "FULL graphs without speculative decoding"
        )
        _diagnostic_target_full_logged = True
    return True


def is_glm53_diagnostic_speculator_eager(vllm_config: object | None) -> bool:
    """Return whether the exact GLM-5.3 MTP3 diagnostic was requested."""
    if os.environ.get(DIAGNOSTIC_SPECULATOR_EAGER_ENV) != "1":
        return False
    if vllm_config is None:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_config, "model_type", None) not in {
        "glm5_next",
        "glm5_next_text",
    }:
        return False
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if getattr(speculative_config, "num_speculative_tokens", None) != 3:
        return False
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    draft_hf_config = getattr(draft_model_config, "hf_config", None)
    if getattr(draft_hf_config, "model_type", None) not in {
        "glm5_next_mtp",
        "glm5_next",
    }:
        return False
    return "Glm5NextMTPModel" in set(
        getattr(draft_model_config, "architectures", ()) or ()
    )


def require_glm53_arena_capacity(vllm_config: object) -> None:
    scheduler = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = int(getattr(scheduler, "max_num_seqs", 0))
    max_num_batched_tokens = int(
        getattr(scheduler, "max_num_batched_tokens", 0)
    )
    if not 0 < max_num_seqs <= MAX_NUM_SEQS:
        raise ValueError(
            "GLM-5.3 mixed-FULL max_num_seqs exceeds the audited persistent "
            f"arena capacity: max_num_seqs={max_num_seqs}, capacity={MAX_NUM_SEQS}"
        )
    if not 0 < max_num_batched_tokens <= MAX_NUM_BATCHED_TOKENS:
        raise ValueError(
            "GLM-5.3 mixed-FULL max_num_batched_tokens exceeds the audited "
            "persistent arena capacity: "
            f"max_num_batched_tokens={max_num_batched_tokens}, "
            f"capacity={MAX_NUM_BATCHED_TOKENS}"
        )


GATE_HELPER = f'''\
import logging as _glm53_logging
import os as _glm53_os

_GLM53_FULL_GRAPH_MAX_NUM_SEQS = {MAX_NUM_SEQS}
_GLM53_FULL_GRAPH_MAX_NUM_BATCHED_TOKENS = {MAX_NUM_BATCHED_TOKENS}
_GLM53_FULL_GRAPH_RECIPE = {_GLM53_RECIPE!r}
_GLM53_DIAGNOSTIC_TARGET_FULL_ENV = {DIAGNOSTIC_TARGET_FULL_ENV!r}
_glm53_diagnostic_target_full_logger = _glm53_logging.getLogger(__name__)
_glm53_diagnostic_target_full_logged = False


def _glm53_backend_name(backend: object | None) -> str | None:
    name = getattr(backend, "name", backend)
    return name.upper() if isinstance(name, str) else None


def is_glm53_full_graph_path(vllm_config: object | None) -> bool:
    """Return whether config selects the one audited mixed-FULL recipe."""
    if vllm_config is None:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_config, "model_type", None) not in {{
        "glm5_next",
        "glm5_next_text",
    }}:
        return False
    if any(
        getattr(hf_config, name, None) != value
        for name, value in _GLM53_FULL_GRAPH_RECIPE.items()
    ):
        return False
    attention_config = getattr(vllm_config, "attention_config", None)
    if _glm53_backend_name(getattr(attention_config, "backend", None)) != "B12X":
        return False
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if (
        getattr(parallel_config, "tensor_parallel_size", None) != 4
        or getattr(parallel_config, "decode_context_parallel_size", None) != 4
        or getattr(parallel_config, "cp_kv_cache_interleave_size", None) != 4
    ):
        return False
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if getattr(speculative_config, "num_speculative_tokens", None) == 3:
        return True
    if (
        speculative_config is not None
        or _glm53_os.environ.get(_GLM53_DIAGNOSTIC_TARGET_FULL_ENV) != "1"
    ):
        return False
    global _glm53_diagnostic_target_full_logged
    if not _glm53_diagnostic_target_full_logged:
        _glm53_diagnostic_target_full_logger.warning(
            "GLM53_DIAGNOSTIC_TARGET_FULL=1: enabling diagnostic target-only "
            "FULL graphs without speculative decoding"
        )
        _glm53_diagnostic_target_full_logged = True
    return True


def require_glm53_arena_capacity(vllm_config: object) -> None:
    scheduler = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = int(getattr(scheduler, "max_num_seqs", 0))
    max_num_batched_tokens = int(
        getattr(scheduler, "max_num_batched_tokens", 0)
    )
    if not 0 < max_num_seqs <= _GLM53_FULL_GRAPH_MAX_NUM_SEQS:
        raise ValueError(
            "GLM-5.3 mixed-FULL max_num_seqs exceeds the audited persistent "
            "arena capacity: "
            f"max_num_seqs={{max_num_seqs}}, "
            f"capacity={{_GLM53_FULL_GRAPH_MAX_NUM_SEQS}}"
        )
    if not 0 < max_num_batched_tokens <= _GLM53_FULL_GRAPH_MAX_NUM_BATCHED_TOKENS:
        raise ValueError(
            "GLM-5.3 mixed-FULL max_num_batched_tokens exceeds the audited "
            "persistent arena capacity: "
            f"max_num_batched_tokens={{max_num_batched_tokens}}, "
            f"capacity={{_GLM53_FULL_GRAPH_MAX_NUM_BATCHED_TOKENS}}"
        )
'''

GDN_OLD = """\
class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
    kv_cache_spec: MambaSpec
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table: bool = True
"""

GDN_CAPABILITY = f"""\
class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
    kv_cache_spec: MambaSpec
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    _glm53_graph_safe_gdn_marker = {GDN_MARKER!r}
    supports_update_block_table: bool = True

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: MambaSpec,
    ) -> AttentionCGSupport:
        if not is_glm53_full_graph_path(vllm_config):
            return AttentionCGSupport.UNIFORM_BATCH
        if getattr(kv_cache_spec, "block_size", None) != 2304:
            return AttentionCGSupport.UNIFORM_BATCH
        require_glm53_arena_capacity(vllm_config)
        from vllm.v1.attention.backends.mla.b12x_mla_sparse import (
            B12xGLM5NextMLASparseMetadataBuilder,
        )

        if (
            getattr(
                B12xGLM5NextMLASparseMetadataBuilder,
                "_glm53_graph_safe_selector_marker",
                None,
            )
            != {SELECTOR_MARKER!r}
        ):
            raise RuntimeError(
                "GLM-5.3 mixed-FULL requires the graph-safe pooled-selector marker"
            )
        return AttentionCGSupport.ALWAYS
"""

GDN_CAPTURE_OLD = """\
    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        \"\"\"
        This method builds the metadata for full cudagraph capture.
        Currently, only decode is supported for full cudagraphs with Mamba.
        \"\"\"
        m = common_attn_metadata

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_bs
        ), (
            f"GDN only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs}), "
            f"and number of tokens ({m.num_actual_tokens}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs})."
        )

        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()

        return self.build(0, m, num_accepted_tokens, num_decode_draft_tokens_cpu)
"""

GDN_CAPTURE_GATED = """\
    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        \"\"\"Build FULL capture metadata under the selected path's capacity contract.\"\"\"
        m = common_attn_metadata

        if is_glm53_full_graph_path(self.vllm_config):
            self.arena.require_fits(
                num_reqs=m.num_reqs,
                num_tokens=m.num_actual_tokens,
            )
            is_prefilling = getattr(m, "is_prefilling", None)
            if is_prefilling is not None and bool(is_prefilling.any()):
                return self.build(0, m, None, None)
            num_accepted_tokens = self.arena.num_accepted_tokens[: m.num_reqs]
            torch.diff(m.query_start_loc, out=num_accepted_tokens)
            num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()
            return self.build(
                0, m, num_accepted_tokens, num_decode_draft_tokens_cpu
            )

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_bs
        ), (
            f"GDN only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs}), "
            f"and number of tokens ({m.num_actual_tokens}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs})."
        )

        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()

        return self.build(0, m, num_accepted_tokens, num_decode_draft_tokens_cpu)
"""

B12X_OLD = """\
class B12xGLM5NextMLASparseMetadataBuilder(B12xMLASparseMetadataBuilder):
    # The pooled selector must commit every fresh or extended prompt row
    # through run_prefill; decode commits only accepted prior rows.
    treat_short_extends_as_decodes: ClassVar[bool] = False
"""

B12X_CAPABILITY = f"""\
class B12xGLM5NextMLASparseMetadataBuilder(B12xMLASparseMetadataBuilder):
    # The pooled selector must commit every fresh or extended prompt row
    # through run_prefill; decode commits only accepted prior rows.
    treat_short_extends_as_decodes: ClassVar[bool] = False
    _glm53_graph_safe_selector_marker = {SELECTOR_MARKER!r}

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        from vllm.v1.attention.backends.gdn_attn import (
            GDNAttentionMetadataBuilder,
            is_glm53_full_graph_path,
            require_glm53_arena_capacity,
        )

        if not is_glm53_full_graph_path(vllm_config):
            return AttentionCGSupport.UNIFORM_BATCH
        if (
            getattr(kv_cache_spec, "block_size", None) != 2304
            or getattr(kv_cache_spec, "head_size", None) != 512
            or getattr(kv_cache_spec, "model_version", None) != "glm5_next"
        ):
            return AttentionCGSupport.UNIFORM_BATCH
        require_glm53_arena_capacity(vllm_config)
        if (
            getattr(
                GDNAttentionMetadataBuilder,
                "_glm53_graph_safe_gdn_marker",
                None,
            )
            != {GDN_MARKER!r}
        ):
            raise RuntimeError(
                "GLM-5.3 mixed-FULL requires the graph-safe GDN arena marker"
            )
        return AttentionCGSupport.ALWAYS
"""

SPECULATOR_IMPORT_OLD = """\
from typing import Any
"""

SPECULATOR_IMPORT_NEW = """\
import os
from typing import Any
"""

SPECULATOR_LOGGER_OLD = """\
logger = init_logger(__name__)
"""

SPECULATOR_LOGGER_NEW = f"""\
logger = init_logger(__name__)

_GLM53_DIAGNOSTIC_SPECULATOR_EAGER_ENV = {DIAGNOSTIC_SPECULATOR_EAGER_ENV!r}
_GLM53_DIAGNOSTIC_FULL_TRACE_ENV = {DIAGNOSTIC_FULL_TRACE_ENV!r}


def _is_glm53_diagnostic_speculator_eager(
    vllm_config: VllmConfig | None,
) -> bool:
    if os.environ.get(_GLM53_DIAGNOSTIC_SPECULATOR_EAGER_ENV) != "1":
        return False
    if vllm_config is None:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_config, "model_type", None) not in {{
        "glm5_next",
        "glm5_next_text",
    }}:
        return False
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if getattr(speculative_config, "num_speculative_tokens", None) != 3:
        return False
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    draft_hf_config = getattr(draft_model_config, "hf_config", None)
    if getattr(draft_hf_config, "model_type", None) not in {{
        "glm5_next_mtp",
        "glm5_next",
    }}:
        return False
    return "Glm5NextMTPModel" in set(
        getattr(draft_model_config, "architectures", ()) or ()
    )


def _glm53_diagnostic_sync(stage: str) -> None:
    if os.environ.get(_GLM53_DIAGNOSTIC_FULL_TRACE_ENV) != "1":
        return
    torch.cuda.synchronize()
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    ):
        logger.warning("D7_SYNC_OK %s", stage)
"""

SPECULATOR_INIT_OLD = """\
    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Initialize cudagraph manager for draft prefill (draft position 0).
        self.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            self.num_speculative_steps + 1,
        )

        # PIECEWISE cudagraphs are not supported for draft decodes.
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        else:
            cudagraph_mode = CUDAGraphMode.NONE

        # Initialize cudagraph manager for draft decodes (draft positions > 0).
        self.decode_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=1,
        )
"""

SPECULATOR_INIT_NEW = """\
    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self._glm53_diagnostic_speculator_eager = (
            _is_glm53_diagnostic_speculator_eager(self.vllm_config)
        )
        if self._glm53_diagnostic_speculator_eager:
            cudagraph_mode = CUDAGraphMode.NONE

        # Initialize cudagraph manager for draft prefill (draft position 0).
        self.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            self.num_speculative_steps + 1,
        )

        # PIECEWISE cudagraphs are not supported for draft decodes.
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        else:
            cudagraph_mode = CUDAGraphMode.NONE

        # Initialize cudagraph manager for draft decodes (draft positions > 0).
        self.decode_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=1,
        )
"""

SPECULATOR_CAPTURE_OLD = """\
    def capture(self) -> None:
        logger.info("Capturing model for speculator...")
        # Reset indices to zeros to prevent stale values from prior
        # dummy runs to cause out-of-bounds indexing during capture.
        self.last_token_indices.zero_()
        self.idx_mapping.zero_()

        # Capture the prefill routine (model forward + compute_logits +
        # sample).
        # For FULL graphs, the entire routine is recorded as one graph.
        # For PIECEWISE, only the model's compiled regions are captured
        # and the rest (compute_logits, gumbel_sample) runs eagerly.
        # Draft prefill reuses the target model's attention metadata at
        # runtime, so capture builds its dummy metadata through the target
        # model runner's builders and buffers.
        assert self.prefill_cudagraph_manager is not None
        if self.prefill_cudagraph_manager.use_breakable_cg:
            self.prefill_cudagraph_manager.init_breakable_cg_runner(self.model)

        self.on_prefill_begin(self.max_num_reqs)
        self.prefill_cudagraph_manager.capture(
            self._prefill,
            self.model_state,
            self.target_input_buffers,
            self.block_tables,
            self.target_attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing prefill CUDA graphs",
        )
        self.on_prefill_end(self.max_num_reqs)

        if self.num_speculative_steps == 1:
            return

        self.on_multi_step_decode_begin(self.max_num_reqs)
        # Capture either the fused decode loop or one decode step per graph.
        assert self.decode_cudagraph_manager is not None
        decode_fn = (
            self._generate_fused_drafts
            if self.use_fused_multi_step_decode
            else self._generate_draft
        )
        self.decode_cudagraph_manager.capture(
            decode_fn,
            self.model_state,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing decode CUDA graphs",
        )
        self.on_multi_step_decode_end(self.max_num_reqs)
"""

SPECULATOR_CAPTURE_NEW = """\
    def capture(self) -> None:
        if (
            getattr(self, "_glm53_diagnostic_speculator_eager", False)
            and self.prefill_cudagraph_manager is not None
            and self.decode_cudagraph_manager is not None
            and self.prefill_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE
            and self.decode_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE
        ):
            logger.warning_once(
                "GLM53_DIAGNOSTIC_SPECULATOR_EAGER=1: "
                "speculator CUDA graph capture disabled; using eager prefill and decode"
            )
            return

        logger.info("Capturing model for speculator...")
        # Reset indices to zeros to prevent stale values from prior
        # dummy runs to cause out-of-bounds indexing during capture.
        self.last_token_indices.zero_()
        self.idx_mapping.zero_()

        # Capture the prefill routine (model forward + compute_logits +
        # sample).
        # For FULL graphs, the entire routine is recorded as one graph.
        # For PIECEWISE, only the model's compiled regions are captured
        # and the rest (compute_logits, gumbel_sample) runs eagerly.
        # Draft prefill reuses the target model's attention metadata at
        # runtime, so capture builds its dummy metadata through the target
        # model runner's builders and buffers.
        assert self.prefill_cudagraph_manager is not None
        if self.prefill_cudagraph_manager.use_breakable_cg:
            self.prefill_cudagraph_manager.init_breakable_cg_runner(self.model)

        self.on_prefill_begin(self.max_num_reqs)
        self.prefill_cudagraph_manager.capture(
            self._prefill,
            self.model_state,
            self.target_input_buffers,
            self.block_tables,
            self.target_attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing prefill CUDA graphs",
        )
        self.on_prefill_end(self.max_num_reqs)

        if self.num_speculative_steps == 1:
            return

        self.on_multi_step_decode_begin(self.max_num_reqs)
        # Capture either the fused decode loop or one decode step per graph.
        assert self.decode_cudagraph_manager is not None
        decode_fn = (
            self._generate_fused_drafts
            if self.use_fused_multi_step_decode
            else self._generate_draft
        )
        self.decode_cudagraph_manager.capture(
            decode_fn,
            self.model_state,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing decode CUDA graphs",
        )
        self.on_multi_step_decode_end(self.max_num_reqs)
"""

SPECULATOR_PREFILL_OLD = """\
        else:
            # The target model's attention metadata and slot mappings
            # can directly be used for draft prefill, because of the
            # identical batch shape and KV cache layout.
            self._prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
            )
"""

SPECULATOR_PREFILL_NEW = """\
        else:
            # The target model's attention metadata and slot mappings
            # can directly be used for draft prefill, because of the
            # identical batch shape and KV cache layout.
            if getattr(self, "_glm53_diagnostic_speculator_eager", False):
                _glm53_diagnostic_sync("before_eager_speculator_prefill")
            self._prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
            )
            if getattr(self, "_glm53_diagnostic_speculator_eager", False):
                _glm53_diagnostic_sync("after_eager_speculator_prefill")
"""

MODEL_RUNNER_IMPORT_OLD = """\
import functools
import gc
"""

MODEL_RUNNER_IMPORT_NEW = """\
import functools
import gc
import os
"""

MODEL_RUNNER_CUDAGRAPH_IMPORT_OLD = """\
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
)
"""

MODEL_RUNNER_CUDAGRAPH_IMPORT_NEW = """\
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    derive_target_execution_branch,
)
"""

MODEL_RUNNER_LOGGER_OLD = """\
logger = init_logger(__name__)
"""

MODEL_RUNNER_LOGGER_NEW = """\
logger = init_logger(__name__)

_GLM53_DIAGNOSTIC_FULL_TRACE_ENV = "GLM53_DIAGNOSTIC_FULL_TRACE"
_GLM53_DIAGNOSTIC_TENSOR_FIELDS = (
    "has_initial_state",
    "spec_query_start_loc",
    "non_spec_query_start_loc",
    "spec_state_indices_tensor",
    "non_spec_state_indices_tensor",
    "spec_sequence_masks",
    "spec_sequence_masks_cpu",
    "spec_token_indx",
    "non_spec_token_indx",
    "num_accepted_tokens",
    "chunk_indices",
    "chunk_offsets",
    "prefill_query_start_loc",
    "prefill_state_indices",
    "prefill_has_initial_state",
    "query_start_loc",
    "query_start_loc_cpu",
    "seq_lens",
    "seq_lens_cpu",
    "block_table",
    "slot_mapping",
    "batch_ptr",
    "token_chunk_offset_ptr",
)
_GLM53_DIAGNOSTIC_SELECTOR_FIELDS = (
    "selector_state_slot_ids",
    "selector_state_is_fresh",
    "selector_num_accepted_tokens",
    "selector_is_prefilling",
    "block_table",
    "slot_mapping",
)
_GLM53_DIAGNOSTIC_BRANCH_FIELDS = (
    "num_prefills",
    "num_prefill_tokens",
    "num_decodes",
    "num_decode_tokens",
    "num_spec_decodes",
    "num_spec_decode_tokens",
    "num_actual_tokens",
    "max_query_len",
)
_GLM53_DIAGNOSTIC_EXPECTED_CONTENT_FIELDS = {
    "input_ids",
    "positions",
    "inputs_embeds",
    "hidden_states",
    "has_initial_state",
    "query_start_loc",
    "query_start_loc_cpu",
    "spec_query_start_loc",
    "non_spec_query_start_loc",
    "seq_lens",
    "seq_lens_cpu",
    "spec_state_indices_tensor",
    "non_spec_state_indices_tensor",
    "spec_sequence_masks",
    "spec_sequence_masks_cpu",
    "spec_token_indx",
    "non_spec_token_indx",
    "num_accepted_tokens",
    "prefill_query_start_loc",
    "prefill_state_indices",
    "prefill_has_initial_state",
    "selector_state_slot_ids",
    "selector_state_is_fresh",
    "selector_num_accepted_tokens",
    "selector_is_prefilling",
    "block_table",
    "slot_mapping",
}
_GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS = {}


def _glm53_diagnostic_trace_enabled() -> bool:
    return os.environ.get(_GLM53_DIAGNOSTIC_FULL_TRACE_ENV) == "1"


def _glm53_diagnostic_is_log_rank() -> bool:
    return (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )


def _glm53_diagnostic_sync(stage: str) -> None:
    if not _glm53_diagnostic_trace_enabled():
        return
    torch.cuda.synchronize()
    if _glm53_diagnostic_is_log_rank():
        logger.warning("D7_SYNC_OK %s", stage)


def _glm53_diagnostic_tensor_summary(name: str, tensor: torch.Tensor) -> str:
    flat = tensor.detach().reshape(-1)
    capacity = int(flat.numel())
    sample = flat[:16].cpu().tolist()
    if capacity:
        minimum = flat.min().item()
        maximum = flat.max().item()
    else:
        minimum = None
        maximum = None
    return (
        f"name={name} shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"data_ptr={tensor.data_ptr()} capacity={capacity} "
        f"values={sample!r} min={minimum!r} max={maximum!r}"
    )


def _glm53_diagnostic_descriptor_key(batch_desc):
    return (
        getattr(getattr(batch_desc, "cg_mode", None), "name", None),
        getattr(batch_desc, "num_reqs", None),
        getattr(batch_desc, "num_tokens", None),
        getattr(batch_desc, "uniform_token_count", None),
        getattr(batch_desc, "max_query_len", None),
        getattr(batch_desc, "num_active_loras", None),
        getattr(
            getattr(batch_desc, "target_execution_branch", None),
            "name",
            None,
        ),
    )


def _glm53_diagnostic_live_extent(name: str, num_reqs: int, num_tokens: int) -> int:
    if "query_start_loc" in name:
        return num_reqs + 1
    if any(
        marker in name
        for marker in (
            "state",
            "seq_lens",
            "block_table",
            "batch_ptr",
        )
    ):
        return num_reqs
    return num_tokens


def _glm53_diagnostic_tensor_snapshot(
    name: str,
    tensor: torch.Tensor,
    *,
    num_reqs: int,
    num_tokens: int,
):
    flat = tensor.detach().reshape(-1)
    capacity = int(flat.numel())
    shape = tuple(tensor.shape)
    live_extent = _glm53_diagnostic_live_extent(name, num_reqs, num_tokens)
    row_width = 1
    if shape:
        first_dim = int(shape[0])
        row_width = capacity // first_dim if first_dim else 1
    tail_start = min(capacity, max(0, live_extent) * row_width)
    values = flat[:16].cpu().tolist()
    tail_values = flat[tail_start : tail_start + 16].cpu().tolist()
    tail = flat[tail_start:]
    if int(tail.numel()):
        tail_min = tail.min().item()
        tail_max = tail.max().item()
        tail_neutral = tail_min in (False, -1, 0) and tail_max in (False, 0)
    else:
        tail_min = None
        tail_max = None
        tail_neutral = True
    if capacity:
        minimum = flat.min().item()
        maximum = flat.max().item()
    else:
        minimum = None
        maximum = None
    return {
        "shape": shape,
        "dtype": str(tensor.dtype),
        "data_ptr": tensor.data_ptr(),
        "capacity": capacity,
        "values": values,
        "tail_values": tail_values,
        "tail_min": tail_min,
        "tail_max": tail_max,
        "tail_neutral": tail_neutral,
        "min": minimum,
        "max": maximum,
    }


def _glm53_diagnostic_named_tensors(value, prefix: str):
    if isinstance(value, torch.Tensor):
        yield prefix, value
        return
    if isinstance(value, dict):
        for name in sorted(value):
            yield from _glm53_diagnostic_named_tensors(
                value[name], f"{prefix}.{name}" if prefix else str(name)
            )
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _glm53_diagnostic_named_tensors(item, f"{prefix}.{index}")
        return
    tensors = getattr(value, "tensors", None)
    if isinstance(tensors, dict):
        yield from _glm53_diagnostic_named_tensors(tensors, prefix)


def _glm53_diagnostic_contract_state(
    *,
    attn_metadata,
    model_inputs,
    slot_mappings,
    num_reqs_actual: int,
    num_tokens_actual: int,
    max_query_len: int | None,
    uniform_token_count: int | None,
    decode_query_len: int | None,
    has_prefill: bool | None,
):
    tensors = {}
    branches = {
        "max_query_len": max_query_len,
        "uniform_token_count": uniform_token_count,
        "decode_query_len": decode_query_len,
    }
    for index, metadata in enumerate(
        _glm53_diagnostic_metadata_objects(attn_metadata)
    ):
        class_name = type(metadata).__name__
        is_gdn = class_name == "GDNAttentionMetadata"
        is_selector = hasattr(metadata, "selector_state_slot_ids")
        if not (is_gdn or is_selector):
            continue
        if is_gdn:
            for name in _GLM53_DIAGNOSTIC_BRANCH_FIELDS:
                branches[name] = getattr(metadata, name, None)
        if is_gdn and has_prefill is None:
            has_prefill = bool(getattr(metadata, "num_prefills", 0))
        for name, value in getattr(metadata, "__dict__", {}).items():
            if isinstance(value, bool) and (
                name.startswith("is_")
                or name.startswith("has_")
                or name.startswith("use_")
            ):
                branches[f"{class_name}.{name}"] = value
        fields = (
            _GLM53_DIAGNOSTIC_TENSOR_FIELDS
            if is_gdn
            else _GLM53_DIAGNOSTIC_SELECTOR_FIELDS
        )
        for name in fields:
            tensor = getattr(metadata, name, None)
            if isinstance(tensor, torch.Tensor):
                path = f"metadata.{index}.{class_name}.{name}"
                tensors[path] = _glm53_diagnostic_tensor_snapshot(
                    name,
                    tensor,
                    num_reqs=num_reqs_actual,
                    num_tokens=num_tokens_actual,
                )
    for root, value in (
        ("model_inputs", model_inputs),
        ("slot_mappings", slot_mappings),
    ):
        for path, tensor in _glm53_diagnostic_named_tensors(value, root):
            tensors[path] = _glm53_diagnostic_tensor_snapshot(
                path.rsplit(".", 1)[-1],
                tensor,
                num_reqs=num_reqs_actual,
                num_tokens=num_tokens_actual,
            )
    branches["has_prefill"] = has_prefill
    return {"branches": branches, "tensors": tensors}


def _glm53_diagnostic_capture_snapshot(
    *,
    batch_desc,
    attn_metadata,
    model_inputs,
    slot_mappings,
    num_reqs_actual: int,
    num_tokens_actual: int,
    max_query_len: int | None,
    uniform_token_count: int | None,
    decode_query_len: int | None,
    has_prefill: bool,
    warmup: bool,
) -> None:
    if not _glm53_diagnostic_trace_enabled():
        return
    key = _glm53_diagnostic_descriptor_key(batch_desc)
    if _glm53_diagnostic_is_log_rank():
        logger.warning(
            "D8_CAPTURE phase=%s key=%r",
            "warmup" if warmup else "recorded",
            key,
        )
    if warmup:
        return
    _GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS[batch_desc] = (
        _glm53_diagnostic_contract_state(
            attn_metadata=attn_metadata,
            model_inputs=model_inputs,
            slot_mappings=slot_mappings,
            num_reqs_actual=num_reqs_actual,
            num_tokens_actual=num_tokens_actual,
            max_query_len=max_query_len,
            uniform_token_count=uniform_token_count,
            decode_query_len=decode_query_len,
            has_prefill=has_prefill,
        )
    )


def _glm53_diagnostic_compare_replay(
    *,
    batch_desc,
    attn_metadata,
    model_inputs,
    slot_mappings,
    num_reqs_actual: int,
    num_tokens_actual: int,
    max_query_len: int | None,
    uniform_token_count: int | None,
    decode_query_len: int | None,
    has_prefill: bool,
) -> bool:
    if not _glm53_diagnostic_trace_enabled():
        return True
    key = _glm53_diagnostic_descriptor_key(batch_desc)
    capture = _GLM53_DIAGNOSTIC_CAPTURE_SNAPSHOTS.get(batch_desc)
    if capture is None:
        if _glm53_diagnostic_is_log_rank():
            logger.warning(
                "D8_MISMATCH field=snapshot capture=%r replay=%r",
                "<missing>",
                key,
            )
        return False
    replay = _glm53_diagnostic_contract_state(
        attn_metadata=attn_metadata,
        model_inputs=model_inputs,
        slot_mappings=slot_mappings,
        num_reqs_actual=num_reqs_actual,
        num_tokens_actual=num_tokens_actual,
        max_query_len=max_query_len,
        uniform_token_count=uniform_token_count,
        decode_query_len=decode_query_len,
        has_prefill=has_prefill,
    )
    mismatches = []
    for name in sorted(set(capture["branches"]) | set(replay["branches"])):
        captured = capture["branches"].get(name, "<missing>")
        current = replay["branches"].get(name, "<missing>")
        if captured != current:
            mismatches.append((f"branch.{name}", captured, current))
    for path in sorted(set(capture["tensors"]) | set(replay["tensors"])):
        captured = capture["tensors"].get(path)
        current = replay["tensors"].get(path)
        if captured is None or current is None:
            mismatches.append((path, captured or "<missing>", current or "<missing>"))
            continue
        for field in ("shape", "dtype", "data_ptr", "capacity"):
            if captured[field] != current[field]:
                mismatches.append(
                    (f"{path}.{field}", captured[field], current[field])
                )
        name = path.rsplit(".", 1)[-1]
        if (
            name in _GLM53_DIAGNOSTIC_EXPECTED_CONTENT_FIELDS
            or path.startswith("model_inputs.")
            or path.startswith("slot_mappings.")
        ):
            if not current["tail_neutral"]:
                mismatches.append(
                    (
                        f"{path}.padded_tail",
                        "neutral",
                        {
                            "values": current["tail_values"],
                            "min": current["tail_min"],
                            "max": current["tail_max"],
                        },
                    )
                )
        else:
            for field in ("values", "min", "max"):
                if captured[field] != current[field]:
                    mismatches.append(
                        (f"{path}.content.{field}", captured[field], current[field])
                    )
    if _glm53_diagnostic_is_log_rank():
        if mismatches:
            for field, captured, current in mismatches:
                logger.warning(
                    "D8_MISMATCH field=%s capture=%r replay=%r",
                    field,
                    captured,
                    current,
                )
        else:
            logger.warning("D8_MATCH key=%r", key)
    return not mismatches


def _glm53_diagnostic_metadata_objects(attn_metadata):
    pending = [attn_metadata]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
            continue
        if isinstance(value, (list, tuple)):
            pending.extend(value)
            continue
        identity = id(value)
        if value is None or identity in seen:
            continue
        seen.add(identity)
        yield value


def _glm53_diagnostic_log_metadata(attn_metadata) -> None:
    if not _glm53_diagnostic_trace_enabled():
        return
    log_rank = _glm53_diagnostic_is_log_rank()
    for index, metadata in enumerate(
        _glm53_diagnostic_metadata_objects(attn_metadata)
    ):
        class_name = type(metadata).__name__
        if class_name == "GDNAttentionMetadata":
            if log_rank:
                logger.warning(
                    "D7_GDN index=%d num_prefills=%r prefill_tokens=%r "
                    "num_decodes=%r decode_tokens=%r num_spec_decodes=%r "
                    "spec_tokens=%r num_actual_tokens=%r num_reqs=%r",
                    index,
                    getattr(metadata, "num_prefills", None),
                    getattr(metadata, "num_prefill_tokens", None),
                    getattr(metadata, "num_decodes", None),
                    getattr(metadata, "num_decode_tokens", None),
                    getattr(metadata, "num_spec_decodes", None),
                    getattr(metadata, "num_spec_decode_tokens", None),
                    getattr(metadata, "num_actual_tokens", None),
                    getattr(metadata, "num_reqs", None),
                )
            for name in _GLM53_DIAGNOSTIC_TENSOR_FIELDS:
                tensor = getattr(metadata, name, None)
                if isinstance(tensor, torch.Tensor):
                    summary = _glm53_diagnostic_tensor_summary(name, tensor)
                    if log_rank:
                        logger.warning(
                            "D7_GDN_TENSOR index=%d %s", index, summary
                        )
        if hasattr(metadata, "selector_state_slot_ids"):
            if log_rank:
                logger.warning(
                    "D7_SELECTOR index=%d num_reqs=%r num_actual_tokens=%r "
                    "num_decodes=%r num_prefills=%r num_decode_tokens=%r "
                    "max_query_len=%r",
                    index,
                    getattr(metadata, "num_reqs", None),
                    getattr(metadata, "num_actual_tokens", None),
                    getattr(metadata, "num_decodes", None),
                    getattr(metadata, "num_prefills", None),
                    getattr(metadata, "num_decode_tokens", None),
                    getattr(metadata, "max_query_len", None),
                )
            for name in _GLM53_DIAGNOSTIC_SELECTOR_FIELDS:
                tensor = getattr(metadata, name, None)
                if isinstance(tensor, torch.Tensor):
                    summary = _glm53_diagnostic_tensor_summary(name, tensor)
                    if log_rank:
                        logger.warning(
                            "D7_SELECTOR_TENSOR index=%d %s", index, summary
                        )


def _glm53_diagnostic_log_replay(
    *,
    batch_desc,
    attn_metadata,
    num_reqs_actual: int,
    num_tokens_actual: int,
    max_query_len: int,
    uniform_token_count: int | None,
    decode_query_len: int | None,
    has_prefill: bool,
    dummy_run: bool,
    is_profile: bool,
) -> None:
    if not _glm53_diagnostic_trace_enabled():
        return
    cg_mode = getattr(batch_desc.cg_mode, "name", str(batch_desc.cg_mode))
    descriptor_key = (
        cg_mode,
        batch_desc.num_reqs,
        batch_desc.num_tokens,
        getattr(batch_desc, "max_query_len", None),
        getattr(batch_desc, "num_active_loras", None),
        getattr(
            getattr(batch_desc, "target_execution_branch", None),
            "name",
            None,
        ),
    )
    if _glm53_diagnostic_is_log_rank():
        logger.warning(
            "D7_TARGET_REPLAY cg_mode=%s descriptor_type=%s descriptor_key=%r "
            "num_reqs_actual=%d num_reqs_padded=%r num_tokens_actual=%d "
            "num_tokens_padded=%d max_query_len=%d uniform_token_count=%r "
            "decode_query_len=%r has_prefill=%r dummy_run=%r warmup=%r profile=%r",
            cg_mode,
            type(batch_desc).__name__,
            descriptor_key,
            num_reqs_actual,
            batch_desc.num_reqs,
            num_tokens_actual,
            batch_desc.num_tokens,
            max_query_len,
            uniform_token_count,
            decode_query_len,
            has_prefill,
            dummy_run,
            dummy_run,
            is_profile,
        )
    _glm53_diagnostic_log_metadata(attn_metadata)
"""

MODEL_RUNNER_REPLAY_OLD = """\
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(scheduler_output)
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
"""

MODEL_RUNNER_DISPATCH_OLD = """\
        batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
        )
"""

MODEL_RUNNER_DISPATCH_NEW = """\
        target_execution_branch = derive_target_execution_branch(
            has_prefill=bool(batch_req_state and batch_req_state.has_prefill),
            has_spec_decode=bool(scheduler_output.scheduled_spec_decode_tokens),
        )
        batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            target_execution_branch=target_execution_branch,
        )
"""

MODEL_RUNNER_CAPTURE_OLD = """\
                    lora_capture_hook=create_lora_capture_hook(self.lora_config, self),
                )
"""

MODEL_RUNNER_CAPTURE_NEW = """\
                    lora_capture_hook=create_lora_capture_hook(self.lora_config, self),
                    diagnostic_capture_hook=_glm53_diagnostic_capture_snapshot,
                    diagnostic_sync_hook=_glm53_diagnostic_sync,
                )
"""

MODEL_RUNNER_REPLAY_NEW = """\
            assert self.cudagraph_manager is not None
            _glm53_diagnostic_sync("before_target_metadata_dump")
            _glm53_diagnostic_log_replay(
                batch_desc=batch_desc,
                attn_metadata=attn_metadata,
                num_reqs_actual=num_reqs,
                num_tokens_actual=num_toks,
                max_query_len=max_query_len,
                uniform_token_count=uniform_tok_count,
                decode_query_len=self.cudagraph_manager.decode_query_len,
                has_prefill=bool(getattr(batch_req_state, "has_prefill", False)),
                dummy_run=dummy_run,
                is_profile=is_profile,
            )
            _glm53_diagnostic_compare_replay(
                batch_desc=batch_desc,
                attn_metadata=attn_metadata,
                model_inputs=model_inputs,
                slot_mappings=slot_mappings_by_layer,
                num_reqs_actual=num_reqs,
                num_tokens_actual=num_toks,
                max_query_len=max_query_len,
                uniform_token_count=uniform_tok_count,
                decode_query_len=self.cudagraph_manager.decode_query_len,
                has_prefill=bool(getattr(batch_req_state, "has_prefill", False)),
            )
            _glm53_diagnostic_sync("after_target_metadata_dump")
            self.kv_connector.pre_forward(scheduler_output)
            _glm53_diagnostic_sync("before_target_graph_replay")
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
            _glm53_diagnostic_sync("after_target_graph_replay")
"""

MODEL_RUNNER_EXTRACTION_OLD = """\
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
"""

MODEL_RUNNER_EXTRACTION_NEW = """\
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                _glm53_diagnostic_sync("after_target_hidden_state_extraction")
            output_intermediate_tensors = None
"""

CUDAGRAPH_BRANCH_IMPORT_OLD = """\
from dataclasses import dataclass
from itertools import groupby, product
"""

CUDAGRAPH_BRANCH_IMPORT_NEW = """\
from dataclasses import dataclass
from enum import Enum, auto
from itertools import groupby, product
"""

CUDAGRAPH_DESCRIPTOR_OLD = """\
@dataclass(frozen=True)
class BatchExecutionDescriptor:
    \"\"\"Describes the shape of the batch and CG mode to run; this is used to make shape
    matches between the capture and runtime.\"\"\"

    cg_mode: CUDAGraphMode
    num_tokens: int
    num_reqs: int | None  # None means no request padding is needed (PIECEWISE graphs)
    uniform_token_count: int | None = None
    # Upper bound on per-request query length. Varlen decode graphs leave
    # uniform_token_count unset, so this is what keeps a prefill batch out of one.
    max_query_len: int | None = None
    num_active_loras: int = 0
"""

CUDAGRAPH_DESCRIPTOR_NEW = """\
class TargetExecutionBranch(Enum):
    \"\"\"Python/kernel branch captured by a target FULL graph.\"\"\"

    UNSPECIFIED = auto()
    PREFILL = auto()
    SPEC_DECODE = auto()
    DECODE = auto()


def derive_target_execution_branch(
    *,
    has_prefill: bool,
    has_spec_decode: bool,
) -> TargetExecutionBranch:
    # Mixed prefill/decode batches execute GDN's prefill branch.
    if has_prefill:
        return TargetExecutionBranch.PREFILL
    if has_spec_decode:
        return TargetExecutionBranch.SPEC_DECODE
    return TargetExecutionBranch.DECODE


def full_graph_execution_branches_compatible(
    captured: TargetExecutionBranch,
    runtime: TargetExecutionBranch,
    *,
    branch_specialized: bool,
) -> bool:
    # UNSPECIFIED preserves the legacy wildcard only for managers outside the
    # narrowly audited GLM-5.3 FULL recipe.
    if not branch_specialized:
        return True
    return captured is not TargetExecutionBranch.UNSPECIFIED and captured is runtime


@dataclass(frozen=True)
class BatchExecutionDescriptor:
    \"\"\"Describes the shape and execution branch captured by a CUDA graph.\"\"\"

    cg_mode: CUDAGraphMode
    num_tokens: int
    num_reqs: int | None  # None means no request padding is needed (PIECEWISE graphs)
    uniform_token_count: int | None = None
    # Upper bound on per-request query length. Varlen decode graphs leave
    # uniform_token_count unset, so this is what keeps a prefill batch out of one.
    max_query_len: int | None = None
    num_active_loras: int = 0
    target_execution_branch: TargetExecutionBranch = TargetExecutionBranch.UNSPECIFIED
"""

CUDAGRAPH_COMPATIBILITY_SIGNATURE_OLD = """\
def _is_compatible(
    desc: BatchExecutionDescriptor,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    num_active_loras: int,
    max_query_len: int | None,
) -> bool:
"""

CUDAGRAPH_COMPATIBILITY_SIGNATURE_NEW = """\
def _is_compatible(
    desc: BatchExecutionDescriptor,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    num_active_loras: int,
    max_query_len: int | None,
    target_execution_branch: TargetExecutionBranch,
    *,
    branch_specialized: bool,
) -> bool:
"""

CUDAGRAPH_COMPATIBILITY_BODY_OLD = """\
    return (
        (
            desc.uniform_token_count is None
            or desc.uniform_token_count == uniform_token_count
        )
        and (
            desc.max_query_len is None
            or (max_query_len is not None and desc.max_query_len >= max_query_len)
        )
        and (desc.num_reqs is None or desc.num_reqs >= num_reqs)
        and desc.num_tokens >= num_tokens
        and desc.num_active_loras == num_active_loras
    )
"""

CUDAGRAPH_COMPATIBILITY_BODY_NEW = """\
    return (
        full_graph_execution_branches_compatible(
            desc.target_execution_branch,
            target_execution_branch,
            branch_specialized=branch_specialized,
        )
        and (
            desc.uniform_token_count is None
            or desc.uniform_token_count == uniform_token_count
        )
        and (
            desc.max_query_len is None
            or (max_query_len is not None and desc.max_query_len >= max_query_len)
        )
        and (desc.num_reqs is None or desc.num_reqs >= num_reqs)
        and desc.num_tokens >= num_tokens
        and desc.num_active_loras == num_active_loras
    )
"""

CUDAGRAPH_MANAGER_BRANCH_FLAG_OLD = """\
        self.decode_query_len = decode_query_len
        self.varlen_decode = varlen_decode

        self.dp_size = vllm_config.parallel_config.data_parallel_size
"""

CUDAGRAPH_MANAGER_BRANCH_FLAG_NEW = """\
        self.decode_query_len = decode_query_len
        self.varlen_decode = varlen_decode
        self._branch_specialized_full_graphs = False
        if cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL:
            from vllm.v1.attention.backends.gdn_attn import (
                is_glm53_full_graph_path,
            )

            self._branch_specialized_full_graphs = is_glm53_full_graph_path(
                vllm_config
            )

        self.dp_size = vllm_config.parallel_config.data_parallel_size
"""

CUDAGRAPH_MIXED_CANDIDATE_OLD = """\
            if mixed_mode:
                # for PIECEWISE graphs there is no limit on requests when replaying
                # i.e. no request padding is needed, so we leave it as None.
                # For breakable PW graphs, break-point kernels read the real batch
                # from the forward context; in-graph kernels handle the token padding
                # themselves from the padded slot_mapping (rows with slot == -1).
                num_reqs = None
                if mixed_mode == CUDAGraphMode.FULL:
                    num_reqs = min(num_tokens, self.max_num_reqs)
                desc = BatchExecutionDescriptor(
                    cg_mode=mixed_mode,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=num_active_loras,
                )
                descs_by_mode[mixed_mode].append(desc)
"""

CUDAGRAPH_MIXED_CANDIDATE_NEW = """\
            if mixed_mode:
                # for PIECEWISE graphs there is no limit on requests when replaying
                # i.e. no request padding is needed, so we leave it as None.
                # For breakable PW graphs, break-point kernels read the real batch
                # from the forward context; in-graph kernels handle the token padding
                # themselves from the padded slot_mapping (rows with slot == -1).
                num_reqs = None
                if mixed_mode == CUDAGraphMode.FULL:
                    num_reqs = min(num_tokens, self.max_num_reqs)
                target_execution_branches = (TargetExecutionBranch.UNSPECIFIED,)
                if (
                    mixed_mode == CUDAGraphMode.FULL
                    and self._branch_specialized_full_graphs
                ):
                    target_execution_branches = (TargetExecutionBranch.PREFILL,)
                    # Non-spec decode has exactly one token per request; a larger
                    # balanced dummy query captures the speculative branch.
                    if num_tokens == num_reqs:
                        target_execution_branches += (TargetExecutionBranch.DECODE,)
                    else:
                        target_execution_branches += (
                            TargetExecutionBranch.SPEC_DECODE,
                        )
                for target_execution_branch in target_execution_branches:
                    # A prefill capture uses the balanced dummy partition. Bounding
                    # max_query_len prevents a more skewed runtime partition from
                    # requiring more KDA chunks than the captured launch.
                    branch_max_query_len = None
                    if target_execution_branch is TargetExecutionBranch.PREFILL:
                        assert num_reqs is not None
                        branch_max_query_len = (num_tokens + num_reqs - 1) // num_reqs
                    desc = BatchExecutionDescriptor(
                        cg_mode=mixed_mode,
                        num_tokens=num_tokens,
                        num_reqs=num_reqs,
                        max_query_len=branch_max_query_len,
                        num_active_loras=num_active_loras,
                        target_execution_branch=target_execution_branch,
                    )
                    descs_by_mode[mixed_mode].append(desc)
"""

CUDAGRAPH_COMPATIBILITY_CALL_OLD = """\
                if _is_compatible(
                    desc,
                    num_reqs,
                    num_tokens,
                    uniform_token_count,
                    effective_loras,
                    max_query_len,
                ):
"""

CUDAGRAPH_COMPATIBILITY_CALL_NEW = """\
                if _is_compatible(
                    desc,
                    num_reqs,
                    num_tokens,
                    uniform_token_count,
                    effective_loras,
                    max_query_len,
                    target_execution_branch,
                    branch_specialized=self._branch_specialized_full_graphs,
                ):
"""

CUDAGRAPH_NONE_DESCRIPTOR_OLD = """\
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=effective_loras,
        )
"""

CUDAGRAPH_NONE_DESCRIPTOR_NEW = """\
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=effective_loras,
            target_execution_branch=target_execution_branch,
        )
"""

CUDAGRAPH_DISPATCH_SIGNATURE_OLD = """\
    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
    ) -> BatchExecutionDescriptor:
"""

CUDAGRAPH_DISPATCH_SIGNATURE_NEW = """\
    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        target_execution_branch: TargetExecutionBranch = (
            TargetExecutionBranch.UNSPECIFIED
        ),
    ) -> BatchExecutionDescriptor:
"""

CUDAGRAPH_CAPTURE_SIGNATURE_OLD = """\
    def capture(
        self,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
"""

CUDAGRAPH_CAPTURE_SIGNATURE_NEW = """\
    def capture(
        self,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing CUDA graphs",
        diagnostic_sync_hook: Callable[[str], None] | None = None,
    ) -> None:
"""

CUDAGRAPH_CAPTURE_FORWARD_OLD = """\
                        with (
                            collect_cuda_graph_capture_resources() as resources,
                            torch.cuda.graph(graph, self.pool),
                        ):
                            forward_fn(CUDAGraphMode.NONE)
                            # Join the offloader copy stream because the last layer
                            # can leave a prefetch pending at capture end.
                            get_offloader().join_after_forward()
"""

CUDAGRAPH_CAPTURE_FORWARD_NEW = """\
                        if diagnostic_sync_hook is not None:
                            diagnostic_sync_hook("before_target_graph_capture")
                        with (
                            collect_cuda_graph_capture_resources() as resources,
                            torch.cuda.graph(graph, self.pool),
                        ):
                            forward_fn(CUDAGraphMode.NONE)
                            # Join the offloader copy stream because the last layer
                            # can leave a prefetch pending at capture end.
                            get_offloader().join_after_forward()
                        if diagnostic_sync_hook is not None:
                            diagnostic_sync_hook("after_target_graph_capture")
"""

MODEL_CUDAGRAPH_CAPTURE_SIGNATURE_OLD = """\
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
"""

MODEL_CUDAGRAPH_CAPTURE_SIGNATURE_NEW = """\
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        diagnostic_capture_hook: Callable[..., None] | None = None,
        diagnostic_sync_hook: Callable[[str], None] | None = None,
    ) -> None:
"""

MODEL_CUDAGRAPH_CAPTURE_HOOK_OLD = """\
            # Capture with dummy rows marked as padding.
            input_buffers.is_padding.fill_(True)

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
"""

MODEL_CUDAGRAPH_CAPTURE_HOOK_NEW = """\
            # Capture with dummy rows marked as padding.
            input_buffers.is_padding.fill_(True)
            if diagnostic_capture_hook is not None:
                diagnostic_capture_hook(
                    batch_desc=desc,
                    attn_metadata=attn_metadata,
                    model_inputs=model_inputs,
                    slot_mappings=slot_mappings,
                    num_reqs_actual=num_reqs,
                    num_tokens_actual=num_tokens,
                    max_query_len=desc.max_query_len,
                    uniform_token_count=desc.uniform_token_count,
                    decode_query_len=self.decode_query_len,
                    has_prefill=None,
                    warmup=warmup,
                )

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
"""

MODEL_CUDAGRAPH_PREPARE_INPUTS_OLD = """\
            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len,
            )
"""

MODEL_CUDAGRAPH_PREPARE_INPUTS_NEW = """\
            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len,
                target_execution_branch=desc.target_execution_branch,
            )
"""

MODEL_CUDAGRAPH_CAPTURE_SUPER_OLD = """\
        super().capture(create_forward_fn, progress_bar_desc)
"""

MODEL_CUDAGRAPH_CAPTURE_SUPER_NEW = """\
        super().capture(
            create_forward_fn,
            progress_bar_desc,
            diagnostic_sync_hook=diagnostic_sync_hook,
        )
"""

PREPARE_CAPTURE_SIGNATURE_OLD = """\
def prepare_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    model_state: ModelState,
    input_buffers: InputBuffers,
    block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    full_cudagraph: bool,
    max_query_len: int | None = None,
) -> AttentionState:
"""

PREPARE_CAPTURE_SIGNATURE_NEW = """\
def prepare_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    model_state: ModelState,
    input_buffers: InputBuffers,
    block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    full_cudagraph: bool,
    max_query_len: int | None = None,
    target_execution_branch: TargetExecutionBranch = (
        TargetExecutionBranch.UNSPECIFIED
    ),
) -> AttentionState:
"""

PREPARE_CAPTURE_INPUT_BATCH_OLD = """\
    input_batch = InputBatch.make_dummy(
        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len
    )
    input_block_tables = block_tables.get_dummy_block_tables(num_reqs)
"""

PREPARE_CAPTURE_INPUT_BATCH_NEW = """\
    input_batch = InputBatch.make_dummy(
        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len
    )
    if target_execution_branch is TargetExecutionBranch.PREFILL:
        input_batch.is_prefilling_np.fill(True)
        input_batch.prefill_len_np[:] = input_batch.num_scheduled_tokens
        input_batch.num_computed_prefill_tokens_np.fill(0)
        input_batch.has_prefill = True
    elif target_execution_branch is TargetExecutionBranch.DECODE:
        assert num_tokens == num_reqs
    input_block_tables = block_tables.get_dummy_block_tables(num_reqs)
"""

DP_UTILS_IMPORT_OLD = """\
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
"""

DP_UTILS_IMPORT_NEW = """\
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    TargetExecutionBranch,
)
"""

DP_SYNC_SIGNATURE_OLD = """\
def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    desired_batch_desc: BatchExecutionDescriptor,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
) -> tuple[BatchExecutionDescriptor, torch.Tensor | None]:
"""

DP_SYNC_SIGNATURE_NEW = """\
def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    desired_batch_desc: BatchExecutionDescriptor,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
    target_execution_branch: TargetExecutionBranch = (
        TargetExecutionBranch.UNSPECIFIED
    ),
) -> tuple[BatchExecutionDescriptor, torch.Tensor | None]:
"""

DP_SYNC_DISPATCH_OLD = """\
    synced_desc = cudagraph_manager.dispatch(
        num_reqs,
        synced_num_tokens,
        synced_uniform_token_count,
        num_active_loras=num_active_loras,
        max_query_len=synced_max_query_len,
    )
"""

DP_SYNC_DISPATCH_NEW = """\
    synced_desc = cudagraph_manager.dispatch(
        num_reqs,
        synced_num_tokens,
        synced_uniform_token_count,
        num_active_loras=num_active_loras,
        max_query_len=synced_max_query_len,
        target_execution_branch=target_execution_branch,
    )
"""

DP_DISPATCH_SIGNATURE_OLD = """\
def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
) -> tuple[BatchExecutionDescriptor, torch.Tensor | None]:
"""

DP_DISPATCH_SIGNATURE_NEW = """\
def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
    target_execution_branch: TargetExecutionBranch = (
        TargetExecutionBranch.UNSPECIFIED
    ),
) -> tuple[BatchExecutionDescriptor, torch.Tensor | None]:
"""

DP_DISPATCH_CALL_OLD = """\
        batch_desc = cudagraph_manager.dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=max_query_len,
        )
"""

DP_DISPATCH_CALL_NEW = """\
        batch_desc = cudagraph_manager.dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=max_query_len,
            target_execution_branch=target_execution_branch,
        )
"""

DP_SYNC_CALL_OLD = """\
    return sync_cudagraph_and_dp_padding(
        cudagraph_manager,
        batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        num_active_loras=num_active_loras,
    )
"""

DP_SYNC_CALL_NEW = """\
    return sync_cudagraph_and_dp_padding(
        cudagraph_manager,
        batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        num_active_loras=num_active_loras,
        target_execution_branch=target_execution_branch,
    )
"""

KDA_INIT_OLD = """\
        max_seqs = int(vllm_config.scheduler_config.max_num_seqs)
        state_index_columns = max(1, self.num_spec + 1)
        if state_index_columns > 8:
            return
        max_tokens = max_seqs * state_index_columns
"""

KDA_INIT_NEW = f"""\
        max_live_seqs = int(vllm_config.scheduler_config.max_num_seqs)
        state_index_columns = max(1, self.num_spec + 1)
        if state_index_columns > 8:
            return
        max_decode_tokens = max_live_seqs * state_index_columns
        max_cudagraph_tokens = int(
            vllm_config.compilation_config.max_cudagraph_capture_size or 0
        )
        max_tokens = max(max_decode_tokens, max_cudagraph_tokens)
        plan_max_seqs = max(
            max_live_seqs,
            (max_tokens + state_index_columns - 1) // state_index_columns,
        )
        max_seqs = plan_max_seqs
        # {KDA_MARKER}
"""

KDA_CAPACITY_FIELDS_OLD = """\
        self._b12x_kda_max_tokens = max_tokens
        self._b12x_kda_max_seqs = max_seqs
        self._b12x_kda_state_index_columns = state_index_columns
"""

KDA_CAPACITY_FIELDS_NEW = """\
        self._b12x_kda_max_tokens = max_tokens
        self._b12x_kda_max_live_seqs = max_live_seqs
        self._b12x_kda_plan_max_seqs = plan_max_seqs
        self._b12x_kda_state_index_columns = state_index_columns
        null_state_index = self.b12x_kda_null_state_index
        self._b12x_kda_null_state_index = (
            -1 if null_state_index is None else int(null_state_index)
        )
"""

KDA_PLAN_MAX_SEQS_OLD = """\
                max_seqs=self._b12x_kda_max_seqs,
"""

KDA_PLAN_MAX_SEQS_NEW = """\
                max_seqs=self._b12x_kda_plan_max_seqs,
"""

KDA_PLAN_NULL_STATE_OLD = """\
                null_state_index=self.b12x_kda_null_state_index,
"""

KDA_PLAN_NULL_STATE_NEW = """\
                null_state_index=self._b12x_kda_null_state_index,
"""

KDA_STATE_BUFFER_OLD = """\
        self.register_buffer(
            "_b12x_kda_state_indices",
            torch.zeros(
                max_seqs,
                state_index_columns,
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
"""

KDA_STATE_BUFFER_NEW = """\
        self.register_buffer(
            "_b12x_kda_state_indices",
            torch.full(
                (max_seqs, state_index_columns),
                self._b12x_kda_null_state_index,
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
"""

KDA_RUNTIME_CAPACITY_OLD = """\
            num_tokens > self._b12x_kda_max_tokens
            or num_requests > self._b12x_kda_max_seqs
            or state_columns > self._b12x_kda_state_index_columns
"""

KDA_RUNTIME_CAPACITY_NEW = """\
            num_tokens > self._b12x_kda_max_tokens
            or num_requests > self._b12x_kda_max_live_seqs
            or state_columns > self._b12x_kda_state_index_columns
"""

KDA_RUNTIME_MESSAGE_OLD = """\
                f"requests={num_requests}/{self._b12x_kda_max_seqs}, "
"""

KDA_RUNTIME_MESSAGE_NEW = """\
                f"requests={num_requests}/{self._b12x_kda_max_live_seqs}, "
"""

KDA_STATE_RESET_OLD = """\
        self._b12x_kda_state_indices.zero_()
"""

KDA_STATE_RESET_NEW = """\
        self._b12x_kda_state_indices.fill_(self._b12x_kda_null_state_index)
"""

KDA_CHUNK_CUMULATIVE_OLD = """\
def _chunk_kda_fwd_with_cumulative_g(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    safe_gate: bool = False,
):
    # `g` must already be chunk-local cumulatively-summed AND scaled by
    # RCP_LN2 (so the downstream exp2-based kernels reproduce exp(g)).
    # Use `chunk_kda_fwd` or `chunk_kda_with_fused_gate_fwd` instead of
    # calling this helper directly unless that invariant is upheld.
    Aqk, A = chunk_kda_fwd_intra(
        q=q,
        k=k,
        gk=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
    )
    w, u, _, kg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        gk=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    del A
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_exp2=True,
    )
    del w, u, kg
    o = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=g,
        A=Aqk,
        h=h,
        o=v,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del Aqk, v_new, h
    return o, final_state
"""

KDA_CHUNK_CUMULATIVE_NEW = """\
def _chunk_kda_fwd_with_cumulative_g(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    safe_gate: bool = False,
):
    # `g` must already be chunk-local cumulatively-summed AND scaled by
    # RCP_LN2 (so the downstream exp2-based kernels reproduce exp(g)).
    # Use `chunk_kda_fwd` or `chunk_kda_with_fused_gate_fwd` instead of
    # calling this helper directly unless that invariant is upheld.
    Aqk, A = chunk_kda_fwd_intra(
        q=q,
        k=k,
        gk=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
    )
    w, u, _, kg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        gk=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    del A
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        use_exp2=True,
    )
    del w, u, kg
    o = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=g,
        A=Aqk,
        h=h,
        o=v,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del Aqk, v_new, h
    return o, final_state
"""

KDA_CHUNK_FWD_OLD = """\
def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
):
    chunk_size = FLA_CHUNK_SIZE
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    g = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # KDA evaluates cumulative gate decays with exp2. Convert from natural-log
    # space so exp(x) is preserved as exp2(x / ln(2)).
    g = g * RCP_LN2
    return _chunk_kda_fwd_with_cumulative_g(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
"""

KDA_CHUNK_FWD_NEW = """\
def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
):
    chunk_size = FLA_CHUNK_SIZE
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    g = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # KDA evaluates cumulative gate decays with exp2. Convert from natural-log
    # space so exp(x) is preserved as exp2(x / ln(2)).
    g = g * RCP_LN2
    return _chunk_kda_fwd_with_cumulative_g(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        chunk_size=chunk_size,
    )
"""

KDA_CHUNK_FUSED_FWD_OLD = """\
def chunk_kda_with_fused_gate_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    lower_bound: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    chunk_size = FLA_CHUNK_SIZE
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    g, beta = fused_kda_gate_chunk_cumsum(
        raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
    )
    return _chunk_kda_fwd_with_cumulative_g(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        safe_gate=lower_bound is not None,
    )
"""

KDA_CHUNK_FUSED_FWD_NEW = """\
def chunk_kda_with_fused_gate_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    lower_bound: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
):
    chunk_size = FLA_CHUNK_SIZE
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    g, beta = fused_kda_gate_chunk_cumsum(
        raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
    )
    return _chunk_kda_fwd_with_cumulative_g(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        chunk_size=chunk_size,
        safe_gate=lower_bound is not None,
    )
"""

KDA_CHUNK_PUBLIC_OLD = """\
def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    **kwargs,
):
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())

    o, final_state = chunk_kda_fwd(
        q=q,
        k=k,
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=scale,
        initial_state=initial_state.contiguous(),
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return o, final_state
"""

KDA_CHUNK_PUBLIC_NEW = f"""\
def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
):
    # {KDA_CHUNK_MARKER}
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())

    o, final_state = chunk_kda_fwd(
        q=q,
        k=k,
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=scale,
        initial_state=initial_state.contiguous(),
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    return o, final_state
"""

KDA_CHUNK_FUSED_PUBLIC_OLD = """\
def chunk_kda_with_fused_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    **kwargs,
):
    \"\"\"Run chunk KDA from raw gate and beta projections.\"\"\"
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())

    o, final_state = chunk_kda_with_fused_gate_fwd(
        q=q,
        k=k,
        v=v.contiguous(),
        raw_g=raw_g.contiguous(),
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        scale=scale,
        initial_state=initial_state.contiguous() if initial_state is not None else None,
        output_final_state=output_final_state,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
    )
    return o, final_state
"""

KDA_CHUNK_FUSED_PUBLIC_NEW = f"""\
def chunk_kda_with_fused_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
):
    \"\"\"Run chunk KDA from raw gate and beta projections.\"\"\"
    # {KDA_CHUNK_MARKER}
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())

    o, final_state = chunk_kda_with_fused_gate_fwd(
        q=q,
        k=k,
        v=v.contiguous(),
        raw_g=raw_g.contiguous(),
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        scale=scale,
        initial_state=initial_state.contiguous() if initial_state is not None else None,
        output_final_state=output_final_state,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    return o, final_state
"""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} anchor, found {count}")
    return source.replace(old, new, 1)


def transform_gdn(source: str) -> str:
    for marker in GDN_REQUIRED_SOURCE_MARKERS:
        if marker not in source:
            raise RuntimeError(f"GDN graph-safe source marker is missing: {marker}")
    source = _replace_once(
        source,
        "class _PersistentGDNMetadataArena:",
        GATE_HELPER + "\n\nclass _PersistentGDNMetadataArena:",
        "GDN helper",
    )
    source = _replace_once(source, GDN_OLD, GDN_CAPABILITY, "GDN capability")
    return _replace_once(
        source,
        GDN_CAPTURE_OLD,
        GDN_CAPTURE_GATED,
        "GDN capture contract",
    )


def transform_b12x(source: str) -> str:
    return _replace_once(source, B12X_OLD, B12X_CAPABILITY, "B12X capability")


def transform_speculator(source: str) -> str:
    replacements = (
        (SPECULATOR_IMPORT_OLD, SPECULATOR_IMPORT_NEW, "speculator os import"),
        (
            SPECULATOR_LOGGER_OLD,
            SPECULATOR_LOGGER_NEW,
            "speculator diagnostic helper",
        ),
        (
            SPECULATOR_INIT_OLD,
            SPECULATOR_INIT_NEW,
            "speculator graph managers",
        ),
        (
            SPECULATOR_CAPTURE_OLD,
            SPECULATOR_CAPTURE_NEW,
            "speculator capture guard",
        ),
        (
            SPECULATOR_PREFILL_OLD,
            SPECULATOR_PREFILL_NEW,
            "speculator eager prefill diagnostics",
        ),
    )
    for old, new, label in replacements:
        source = _replace_once(source, old, new, label)
    return source


def transform_model_runner(source: str) -> str:
    replacements = (
        (
            MODEL_RUNNER_IMPORT_OLD,
            MODEL_RUNNER_IMPORT_NEW,
            "model runner os import",
        ),
        (
            MODEL_RUNNER_CUDAGRAPH_IMPORT_OLD,
            MODEL_RUNNER_CUDAGRAPH_IMPORT_NEW,
            "model runner branch helper import",
        ),
        (
            MODEL_RUNNER_LOGGER_OLD,
            MODEL_RUNNER_LOGGER_NEW,
            "model runner diagnostic helpers",
        ),
        (
            MODEL_RUNNER_DISPATCH_OLD,
            MODEL_RUNNER_DISPATCH_NEW,
            "model runner branch dispatch",
        ),
        (
            MODEL_RUNNER_CAPTURE_OLD,
            MODEL_RUNNER_CAPTURE_NEW,
            "target capture diagnostics",
        ),
        (
            MODEL_RUNNER_REPLAY_OLD,
            MODEL_RUNNER_REPLAY_NEW,
            "target full replay diagnostics",
        ),
        (
            MODEL_RUNNER_EXTRACTION_OLD,
            MODEL_RUNNER_EXTRACTION_NEW,
            "target hidden-state diagnostics",
        ),
    )
    for old, new, label in replacements:
        source = _replace_once(source, old, new, label)
    return source


def transform_cudagraph_utils(source: str) -> str:
    replacements = (
        (
            CUDAGRAPH_BRANCH_IMPORT_OLD,
            CUDAGRAPH_BRANCH_IMPORT_NEW,
            "cudagraph branch enum import",
        ),
        (
            CUDAGRAPH_DESCRIPTOR_OLD,
            CUDAGRAPH_DESCRIPTOR_NEW,
            "branch-specialized descriptor",
        ),
        (
            CUDAGRAPH_COMPATIBILITY_SIGNATURE_OLD,
            CUDAGRAPH_COMPATIBILITY_SIGNATURE_NEW,
            "branch compatibility signature",
        ),
        (
            CUDAGRAPH_COMPATIBILITY_BODY_OLD,
            CUDAGRAPH_COMPATIBILITY_BODY_NEW,
            "branch compatibility body",
        ),
        (
            CUDAGRAPH_MANAGER_BRANCH_FLAG_OLD,
            CUDAGRAPH_MANAGER_BRANCH_FLAG_NEW,
            "branch-specialized manager flag",
        ),
        (
            CUDAGRAPH_MIXED_CANDIDATE_OLD,
            CUDAGRAPH_MIXED_CANDIDATE_NEW,
            "branch-specialized FULL candidates",
        ),
        (
            CUDAGRAPH_DISPATCH_SIGNATURE_OLD,
            CUDAGRAPH_DISPATCH_SIGNATURE_NEW,
            "branch dispatch signature",
        ),
        (
            CUDAGRAPH_COMPATIBILITY_CALL_OLD,
            CUDAGRAPH_COMPATIBILITY_CALL_NEW,
            "branch compatibility dispatch",
        ),
        (
            CUDAGRAPH_NONE_DESCRIPTOR_OLD,
            CUDAGRAPH_NONE_DESCRIPTOR_NEW,
            "fail-closed branch descriptor",
        ),
        (
            CUDAGRAPH_CAPTURE_SIGNATURE_OLD,
            CUDAGRAPH_CAPTURE_SIGNATURE_NEW,
            "base cudagraph capture signature",
        ),
        (
            CUDAGRAPH_CAPTURE_FORWARD_OLD,
            CUDAGRAPH_CAPTURE_FORWARD_NEW,
            "recorded cudagraph forward markers",
        ),
        (
            MODEL_CUDAGRAPH_CAPTURE_SIGNATURE_OLD,
            MODEL_CUDAGRAPH_CAPTURE_SIGNATURE_NEW,
            "model cudagraph capture signature",
        ),
        (
            MODEL_CUDAGRAPH_PREPARE_INPUTS_OLD,
            MODEL_CUDAGRAPH_PREPARE_INPUTS_NEW,
            "branch-specific capture inputs",
        ),
        (
            MODEL_CUDAGRAPH_CAPTURE_HOOK_OLD,
            MODEL_CUDAGRAPH_CAPTURE_HOOK_NEW,
            "model cudagraph snapshot hook",
        ),
        (
            MODEL_CUDAGRAPH_CAPTURE_SUPER_OLD,
            MODEL_CUDAGRAPH_CAPTURE_SUPER_NEW,
            "model cudagraph callback forwarding",
        ),
        (
            PREPARE_CAPTURE_SIGNATURE_OLD,
            PREPARE_CAPTURE_SIGNATURE_NEW,
            "capture input branch signature",
        ),
        (
            PREPARE_CAPTURE_INPUT_BATCH_OLD,
            PREPARE_CAPTURE_INPUT_BATCH_NEW,
            "branch-correct dummy batch",
        ),
    )
    for old, new, label in replacements:
        source = _replace_once(source, old, new, label)
    return source


def transform_dp_utils(source: str) -> str:
    replacements = (
        (DP_UTILS_IMPORT_OLD, DP_UTILS_IMPORT_NEW, "DP branch enum import"),
        (
            DP_SYNC_SIGNATURE_OLD,
            DP_SYNC_SIGNATURE_NEW,
            "DP sync branch signature",
        ),
        (
            DP_SYNC_DISPATCH_OLD,
            DP_SYNC_DISPATCH_NEW,
            "DP synced branch dispatch",
        ),
        (
            DP_DISPATCH_SIGNATURE_OLD,
            DP_DISPATCH_SIGNATURE_NEW,
            "DP dispatch branch signature",
        ),
        (
            DP_DISPATCH_CALL_OLD,
            DP_DISPATCH_CALL_NEW,
            "DP local branch dispatch",
        ),
        (DP_SYNC_CALL_OLD, DP_SYNC_CALL_NEW, "DP branch sync forwarding"),
    )
    for old, new, label in replacements:
        source = _replace_once(source, old, new, label)
    return source


def kda_plan_max_seqs(
    *,
    max_live_seqs: int,
    max_tokens: int,
    state_index_columns: int,
) -> int:
    if max_live_seqs <= 0 or max_tokens <= 0 or state_index_columns <= 0:
        raise ValueError("KDA capacities must be positive")
    return max(
        max_live_seqs,
        (max_tokens + state_index_columns - 1) // state_index_columns,
    )


def transform_kda(source: str) -> str:
    replacements = (
        (KDA_INIT_OLD, KDA_INIT_NEW, "KDA capacity"),
        (
            KDA_CAPACITY_FIELDS_OLD,
            KDA_CAPACITY_FIELDS_NEW,
            "KDA capacity fields",
        ),
        (KDA_PLAN_MAX_SEQS_OLD, KDA_PLAN_MAX_SEQS_NEW, "KDA plan rows"),
        (KDA_PLAN_NULL_STATE_OLD, KDA_PLAN_NULL_STATE_NEW, "KDA plan null state"),
        (KDA_STATE_BUFFER_OLD, KDA_STATE_BUFFER_NEW, "KDA state buffer"),
        (
            KDA_RUNTIME_CAPACITY_OLD,
            KDA_RUNTIME_CAPACITY_NEW,
            "KDA live request capacity",
        ),
        (
            KDA_RUNTIME_MESSAGE_OLD,
            KDA_RUNTIME_MESSAGE_NEW,
            "KDA live capacity error",
        ),
        (KDA_STATE_RESET_OLD, KDA_STATE_RESET_NEW, "KDA state reset"),
    )
    for old, new, label in replacements:
        source = _replace_once(source, old, new, label)
    return source


def transform_kda_chunk(source: str) -> str:
    replacements = (
        (
            KDA_CHUNK_CUMULATIVE_OLD,
            KDA_CHUNK_CUMULATIVE_NEW,
            "KDA cumulative chunk metadata",
        ),
        (KDA_CHUNK_FWD_OLD, KDA_CHUNK_FWD_NEW, "KDA forward chunk metadata"),
        (
            KDA_CHUNK_FUSED_FWD_OLD,
            KDA_CHUNK_FUSED_FWD_NEW,
            "KDA fused forward chunk metadata",
        ),
        (
            KDA_CHUNK_PUBLIC_OLD,
            KDA_CHUNK_PUBLIC_NEW,
            "KDA public chunk metadata",
        ),
        (
            KDA_CHUNK_FUSED_PUBLIC_OLD,
            KDA_CHUNK_FUSED_PUBLIC_NEW,
            "KDA fused public chunk metadata",
        ),
    )
    for old, new, label in replacements:
        source = _replace_once(source, old, new, label)
    return source


def _patch_one(
    root: Path,
    relative: Path,
    before_sha256: str,
    after_sha256: str,
    transform,
) -> str:
    target = root / relative
    original = target.read_bytes()
    digest = _digest(original)
    if after_sha256 != "TO_BE_COMPUTED" and digest == after_sha256:
        return digest
    if digest != before_sha256:
        raise RuntimeError(
            f"refusing to patch unexpected {relative} digest {digest}"
        )
    transformed = transform(original.decode()).encode()
    transformed_digest = _digest(transformed)
    if (
        after_sha256 != "TO_BE_COMPUTED"
        and transformed_digest != after_sha256
    ):
        raise RuntimeError(
            f"patched {relative} digest mismatch: expected {after_sha256}, "
            f"got {transformed_digest}"
        )
    target.write_bytes(transformed)
    return transformed_digest


def patch_tree(root: Path) -> dict[str, str]:
    selector = root / "vllm/models/glm5next/nvidia/pooled_indexer.py"
    runner = root / "vllm/v1/worker/gpu_model_runner.py"
    selector_source = selector.read_text()
    runner_source = runner.read_text()
    for marker in SELECTOR_REQUIRED_SOURCE_MARKERS:
        if marker not in selector_source:
            raise RuntimeError(
                f"pooled-selector graph-safe source marker is missing: {marker}"
            )
    for marker in RUNNER_REQUIRED_SOURCE_MARKERS:
        if marker not in runner_source:
            raise RuntimeError(
                f"uniform-decode source marker is missing: {marker}"
            )
    return {
        str(GDN_RELATIVE): _patch_one(
            root,
            GDN_RELATIVE,
            GDN_BEFORE_SHA256,
            GDN_AFTER_SHA256,
            transform_gdn,
        ),
        str(B12X_RELATIVE): _patch_one(
            root,
            B12X_RELATIVE,
            B12X_BEFORE_SHA256,
            B12X_AFTER_SHA256,
            transform_b12x,
        ),
        str(KDA_RELATIVE): _patch_one(
            root,
            KDA_RELATIVE,
            KDA_BEFORE_SHA256,
            KDA_AFTER_SHA256,
            transform_kda,
        ),
        str(KDA_CHUNK_RELATIVE): _patch_one(
            root,
            KDA_CHUNK_RELATIVE,
            KDA_CHUNK_BEFORE_SHA256,
            KDA_CHUNK_AFTER_SHA256,
            transform_kda_chunk,
        ),
        str(SPECULATOR_RELATIVE): _patch_one(
            root,
            SPECULATOR_RELATIVE,
            SPECULATOR_BEFORE_SHA256,
            SPECULATOR_AFTER_SHA256,
            transform_speculator,
        ),
        str(MODEL_RUNNER_RELATIVE): _patch_one(
            root,
            MODEL_RUNNER_RELATIVE,
            MODEL_RUNNER_BEFORE_SHA256,
            MODEL_RUNNER_AFTER_SHA256,
            transform_model_runner,
        ),
        str(CUDAGRAPH_UTILS_RELATIVE): _patch_one(
            root,
            CUDAGRAPH_UTILS_RELATIVE,
            CUDAGRAPH_UTILS_BEFORE_SHA256,
            CUDAGRAPH_UTILS_AFTER_SHA256,
            transform_cudagraph_utils,
        ),
        str(DP_UTILS_RELATIVE): _patch_one(
            root,
            DP_UTILS_RELATIVE,
            DP_UTILS_BEFORE_SHA256,
            DP_UTILS_AFTER_SHA256,
            transform_dp_utils,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for relative, digest in patch_tree(args.root).items():
        print(f"{relative}={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
