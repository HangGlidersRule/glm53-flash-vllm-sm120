from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/capability-gate-overlay"
PATCH = LANE / "patch_vllm_glm53_capability_gate.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"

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
ROOTFS_BASE_IMAGE_ID = (
    "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
)


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_capability_gate", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(
    *,
    model_type: str = "glm5_next",
    attention_backend: str = "B12X",
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 8192,
    dcp: int = 4,
    interleave: int = 4,
    tp: int = 4,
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
        attention_config=SimpleNamespace(
            backend=SimpleNamespace(name=attention_backend)
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=interleave,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        speculative_config=(
            None
            if num_speculative_tokens is None
            else SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
        ),
    )


def test_default_mtp3_recipe_remains_eligible_without_diagnostic_env(monkeypatch):
    monkeypatch.delenv("GLM53_DIAGNOSTIC_TARGET_FULL", raising=False)
    patcher = load_patch()
    assert patcher.is_glm53_full_graph_path(config())


def test_no_mtp_recipe_requires_exact_diagnostic_opt_in(monkeypatch, caplog):
    patcher = load_patch()
    no_mtp = config(num_speculative_tokens=None)

    monkeypatch.delenv("GLM53_DIAGNOSTIC_TARGET_FULL", raising=False)
    assert not patcher.is_glm53_full_graph_path(no_mtp)

    monkeypatch.setenv("GLM53_DIAGNOSTIC_TARGET_FULL", "1")
    with caplog.at_level("WARNING"):
        assert patcher.is_glm53_full_graph_path(no_mtp)
        assert patcher.is_glm53_full_graph_path(no_mtp)
    diagnostic_logs = [
        record
        for record in caplog.records
        if "GLM53_DIAGNOSTIC_TARGET_FULL=1" in record.getMessage()
    ]
    assert len(diagnostic_logs) == 1


@pytest.mark.parametrize("value", ["", "0", "true", "01", "2"])
def test_no_mtp_recipe_rejects_invalid_diagnostic_env(monkeypatch, value):
    monkeypatch.setenv("GLM53_DIAGNOSTIC_TARGET_FULL", value)
    assert not load_patch().is_glm53_full_graph_path(
        config(num_speculative_tokens=None)
    )


def test_diagnostic_no_mtp_recipe_remains_narrowly_gated(monkeypatch):
    monkeypatch.setenv("GLM53_DIAGNOSTIC_TARGET_FULL", "1")
    patcher = load_patch()
    assert not patcher.is_glm53_full_graph_path(
        config(num_speculative_tokens=None, dcp=1)
    )

    for changed in (
        {"model_type": "deepseek_v3"},
        {"attention_backend": "FLASH_ATTN"},
        {"dcp": 1},
        {"interleave": 8},
        {"tp": 2},
        {"num_speculative_tokens": 5},
    ):
        assert not patcher.is_glm53_full_graph_path(config(**changed))

    wrong_recipe = config()
    wrong_recipe.model_config.hf_text_config.index_topk = 1024
    assert not patcher.is_glm53_full_graph_path(wrong_recipe)


def test_scheduler_capacity_is_checked_before_capability_is_advertised():
    patcher = load_patch()
    patcher.require_glm53_arena_capacity(config())

    with pytest.raises(ValueError, match="max_num_seqs.*8"):
        patcher.require_glm53_arena_capacity(config(max_num_seqs=9))
    with pytest.raises(ValueError, match="max_num_batched_tokens.*32768"):
        patcher.require_glm53_arena_capacity(
            config(max_num_batched_tokens=32769)
        )


def test_patch_adds_reciprocal_source_markers_and_narrow_capabilities():
    patcher = load_patch()

    assert patcher.GDN_MARKER == "fixed-address-gdn-metadata-v1"
    assert patcher.SELECTOR_MARKER == "fixed-address-vectorized-pooled-selector-v1"
    assert patcher.KDA_MARKER == "full-graph-kda-capacity-v1"
    assert "AttentionCGSupport.ALWAYS" in patcher.GDN_CAPABILITY
    assert "AttentionCGSupport.ALWAYS" in patcher.B12X_CAPABILITY
    assert "AttentionCGSupport.UNIFORM_BATCH" in patcher.GDN_CAPABILITY
    assert "AttentionCGSupport.UNIFORM_BATCH" in patcher.B12X_CAPABILITY
    assert "_glm53_graph_safe_gdn_marker" in patcher.GDN_CAPABILITY
    assert "_glm53_graph_safe_selector_marker" in patcher.B12X_CAPABILITY
    assert "require_glm53_arena_capacity" in patcher.GATE_HELPER
    assert "is_glm53_full_graph_path(self.vllm_config)" in (
        patcher.GDN_CAPTURE_GATED
    )
    assert "self.arena.require_fits(" in patcher.GDN_CAPTURE_GATED
    assert "self.arena.num_accepted_tokens" in patcher.GDN_CAPTURE_GATED
    assert "torch.diff(m.query_start_loc, out=num_accepted_tokens)" in (
        patcher.GDN_CAPTURE_GATED
    )
    assert "GDN only supports decode-only full CUDAGraph capture" in (
        patcher.GDN_CAPTURE_GATED
    )
    assert "max_num_batched_tokens" not in patcher.KDA_INIT_OLD
    assert "max_cudagraph_capture_size" in patcher.KDA_INIT_NEW
    assert "max(max_decode_tokens, max_cudagraph_tokens)" in patcher.KDA_INIT_NEW


def test_kda_transform_replaces_decode_only_capacity_and_fails_closed():
    patcher = load_patch()
    source = "\n".join(
        (
            patcher.KDA_INIT_OLD,
            patcher.KDA_CAPACITY_FIELDS_OLD,
            patcher.KDA_PLAN_MAX_SEQS_OLD,
            patcher.KDA_PLAN_NULL_STATE_OLD,
            patcher.KDA_STATE_BUFFER_OLD,
            patcher.KDA_RUNTIME_CAPACITY_OLD,
            patcher.KDA_RUNTIME_MESSAGE_OLD,
            patcher.KDA_STATE_RESET_OLD,
        )
    )
    transformed = patcher.transform_kda(source)

    assert "max_tokens = max_seqs * state_index_columns" not in transformed
    assert "max_decode_tokens = max_live_seqs * state_index_columns" in transformed
    assert "max_cudagraph_tokens = int(" in transformed
    assert "max_tokens = max(max_decode_tokens, max_cudagraph_tokens)" in transformed
    assert "plan_max_seqs = max(" in transformed
    assert "_b12x_kda_max_live_seqs = max_live_seqs" in transformed
    assert "_b12x_kda_plan_max_seqs = plan_max_seqs" in transformed
    assert "max_seqs=self._b12x_kda_plan_max_seqs" in transformed
    assert "num_requests > self._b12x_kda_max_live_seqs" in transformed
    assert "_b12x_kda_state_indices.fill_(" in transformed
    assert "_b12x_kda_null_state_index" in transformed
    assert patcher.KDA_MARKER in transformed

    with pytest.raises(RuntimeError, match="expected one KDA capacity anchor"):
        patcher.transform_kda(source + patcher.KDA_INIT_OLD)


def test_kda_plan_capacity_reproduces_and_fixes_exact_caps_failure():
    patcher = load_patch()

    class Caps:
        def __init__(self, *, max_tokens, max_seqs, state_index_columns):
            if max_tokens > max_seqs * state_index_columns:
                raise ValueError(
                    "max_tokens must fit max_seqs * state_index_columns, got "
                    f"{max_tokens} > {max_seqs} * {state_index_columns}"
                )

    with pytest.raises(
        ValueError,
        match=r"max_tokens must fit max_seqs \* state_index_columns, got 32 > 4 \* 4",
    ):
        Caps(max_tokens=32, max_seqs=4, state_index_columns=4)

    plan_max_seqs = patcher.kda_plan_max_seqs(
        max_live_seqs=4,
        max_tokens=32,
        state_index_columns=4,
    )
    assert plan_max_seqs == 8
    Caps(
        max_tokens=32,
        max_seqs=plan_max_seqs,
        state_index_columns=4,
    )


def test_gate_preserves_pointer_stable_implementations_and_prefill_guard():
    patcher = load_patch()

    assert patcher.GDN_BEFORE_SHA256 == (
        "31a3e760bf086712862469917bd23355e04ec402b7dfb793ae8e5cb45d9b8276"
    )
    assert patcher.B12X_BEFORE_SHA256 == (
        "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
    )
    assert "_PersistentGDNMetadataArena" in patcher.GDN_REQUIRED_SOURCE_MARKERS
    assert (
        "_PersistentPooledSelectorArena"
        in patcher.SELECTOR_REQUIRED_SOURCE_MARKERS
    )
    assert patcher.KDA_BEFORE_SHA256 == (
        "4e4def6f1cabde9f8e4fb587401decfa9d3a4ff448d1562158c33c4410617fed"
    )
    assert patcher.KDA_AFTER_SHA256 not in {"TO_BE_COMPUTED", "0" * 64}
    assert patcher.KDA_CHUNK_BEFORE_SHA256 == (
        "d5117277381f026cb9207bdd8adc698b274bc52a456b2262641498db35c94a35"
    )
    assert patcher.KDA_CHUNK_AFTER_SHA256 not in {"TO_BE_COMPUTED", "0" * 64}
    assert patcher.KDA_CHUNK_MARKER == "precomputed-kda-chunks-v1"
    assert "GLM53_CUDAGRAPH_DISPATCH" in patcher.RUNNER_REQUIRED_SOURCE_MARKERS
    assert "compute_iteration_details(scheduler_output)" in (
        patcher.RUNNER_REQUIRED_SOURCE_MARKERS
    )


def test_runtime_verifier_proves_both_builders_and_full_mode_without_downgrade():
    source = VERIFIER.read_text()
    for contract in (
        "GDNAttentionMetadataBuilder.get_cudagraph_support",
        "B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support",
        "AttentionCGSupport.ALWAYS",
        "CUDAGraphMode.FULL",
        "resolve_cudagraph_mode_and_sizes",
        "is_glm53_full_graph_path",
        "require_glm53_arena_capacity",
        "fixed-address-gdn-metadata-v1",
        "fixed-address-vectorized-pooled-selector-v1",
        "_PersistentGDNMetadataArena",
        "_PersistentPooledSelectorArena",
        "KimiGatedDeltaNetAttention",
        "_b12x_kda_max_tokens",
        "_b12x_kda_max_live_seqs",
        "_b12x_kda_plan_max_seqs",
        "plan_seqs=8",
        "live_seqs=4",
        "columns=4",
        "padded KDA state rows are not null",
        "full-graph-kda-capacity-v1",
        "GLM53_CUDAGRAPH_DISPATCH",
        "compute_iteration_details(scheduler_output)",
        "data_ptr",
        "build_for_cudagraph_capture",
        "num_actual_tokens",
        "num_accepted_tokens",
        "max_cudagraph_capture_size",
        "max_tokens >= 32",
        "requests=4",
        "state_columns=4",
        "GLM53_DIAGNOSTIC_TARGET_FULL",
        "default-no-mtp=UNIFORM_BATCH/FULL_DECODE_ONLY",
        "diagnostic-no-mtp=ALWAYS/FULL",
        "default-mtp3=ALWAYS/FULL",
        "verify_precomputed_kda_chunks",
        "precomputed-kda-chunks-v1",
        "chunk_offsets",
        "prepare_chunk_indices",
        "_chunk_kda_fwd_with_cumulative_g",
        "GLM53_DIAGNOSTIC_SPECULATOR_EAGER",
        "target=FULL speculator=NONE/NONE",
        "default-speculator=FULL/FULL_DECODE_ONLY",
        "invalid-speculator-env=FULL/FULL_DECODE_ONLY",
        "non-glm-speculator=FULL/FULL_DECODE_ONLY",
        "verify_speculator_eager_diagnostic",
        "GLM53_DIAGNOSTIC_FULL_TRACE",
        "verify_full_trace_diagnostic",
        "D7_TARGET_REPLAY",
        "D7_SYNC_OK",
        "D8_CAPTURE",
        "D8_MISMATCH",
        "D8_MATCH",
        "before_target_graph_capture",
        "after_target_graph_capture",
        "verify_branch_specialized_dispatch",
        "TargetExecutionBranch",
        "branch-keys=PREFILL/SPEC_DECODE/DECODE",
        "prefill-4x20=scalar/tensor-pointer-match",
        "connector_validate_mamba_step_alignment",
        "connector-alignment-abi=one-arg/two-arg/resolved-2304",
    ):
        assert contract in source


def test_phase_d10_image_is_consolidated_verified_and_non_deploying():
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text()

    assert f"ARG ROOTFS_BASE_IMAGE_ID={ROOTFS_BASE_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_C5_IMAGE_ID={PHASE_C5_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D1_IMAGE_ID={PHASE_D1_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D2_IMAGE_ID={PHASE_D2_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D3_IMAGE_ID={PHASE_D3_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D4_IMAGE_ID={PHASE_D4_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D5_IMAGE_ID={PHASE_D5_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D6_IMAGE_ID={PHASE_D6_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D7_IMAGE_ID={PHASE_D7_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D8_IMAGE_ID={PHASE_D8_IMAGE_ID}" in dockerfile
    assert f"ARG PHASE_D9_IMAGE_ID={PHASE_D9_IMAGE_ID}" in dockerfile
    assert dockerfile.count("FROM ${ROOTFS_BASE_IMAGE}") == 1
    assert dockerfile.count("\nRUN ") == 1
    assert "\nCOPY " not in dockerfile
    assert "RUN --mount=type=bind" in dockerfile
    for phase in (
        "patch-glm53-truthful-graph-dispatch",
        "patch-glm53-gdn-metadata-arena",
        "patch-glm53-pooled-selector-graph",
        "verify-glm53-lmcache-dcp-layout",
        "patch-glm53-capability-gate",
        "verify-glm53-capability-gate",
    ):
        assert phase in dockerfile
    for label in (
        'io.github.devinkuhn.glm53.phase="D10"',
        "io.github.devinkuhn.glm53.phase-d3-source.digest",
        "io.github.devinkuhn.glm53.phase-d4-source.digest",
        "io.github.devinkuhn.glm53.phase-d5-source.digest",
        "io.github.devinkuhn.glm53.phase-d6-source.digest",
        "io.github.devinkuhn.glm53.phase-d7-source.digest",
        "io.github.devinkuhn.glm53.phase-d8-source.digest",
        "io.github.devinkuhn.glm53.phase-d9-source.digest",
        'io.github.devinkuhn.glm53.lmcache-alignment-abi="resolved-geometry-v1"',
        'io.github.devinkuhn.glm53.diagnostic-target-full-env="GLM53_DIAGNOSTIC_TARGET_FULL=1"',
        'io.github.devinkuhn.glm53.diagnostic-speculator-eager-env="GLM53_DIAGNOSTIC_SPECULATOR_EAGER=1"',
        'io.github.devinkuhn.glm53.diagnostic-full-trace-env="GLM53_DIAGNOSTIC_FULL_TRACE=1"',
        'io.github.devinkuhn.glm53.diagnostic-speculator-mode="NONE"',
        'io.github.devinkuhn.glm53.gdn-cudagraph-support="ALWAYS"',
        'io.github.devinkuhn.glm53.mixed-full-qualified="capability-gated"',
        "io.github.devinkuhn.glm53.phase-c5-source.digest",
        "io.github.devinkuhn.glm53.phase-d2-source.digest",
        "io.github.devinkuhn.glm53.gdn-source-marker",
        "io.github.devinkuhn.glm53.selector-source-marker",
        'io.github.devinkuhn.glm53.kda-capacity="full-graph"',
        'io.github.devinkuhn.glm53.kda-plan-max-num-seqs="8"',
        'io.github.devinkuhn.glm53.kda-live-max-num-seqs="4"',
        'io.github.devinkuhn.glm53.kda-state-index-columns="4"',
        "io.github.devinkuhn.glm53.kda-source-marker",
        'io.github.devinkuhn.glm53.kda-chunk-metadata="precomputed"',
        'io.github.devinkuhn.glm53.kda-chunk-source-marker="precomputed-kda-chunks-v1"',
        'io.github.devinkuhn.glm53.full-graph-identity="target-execution-branch"',
        'io.github.devinkuhn.glm53.full-graph-branches="PREFILL,SPEC_DECODE,DECODE"',
        'io.github.devinkuhn.glm53.full-graph-missing-branch="NONE"',
    ):
        assert label in dockerfile

    assert PHASE_C5_IMAGE_ID in build
    assert PHASE_D1_IMAGE_ID in build
    assert PHASE_D2_IMAGE_ID in build
    assert PHASE_D3_IMAGE_ID in build
    assert PHASE_D4_IMAGE_ID in build
    assert PHASE_D5_IMAGE_ID in build
    assert PHASE_D6_IMAGE_ID in build
    assert PHASE_D7_IMAGE_ID in build
    assert PHASE_D8_IMAGE_ID in build
    assert PHASE_D9_IMAGE_ID in build
    assert ROOTFS_BASE_IMAGE_ID in build
    assert "(( image_layers <= 127 ))" in build
    assert "--network=none" in build
    assert "verify_no_secrets.py" in build
    for forbidden in (
        "docker push",
        "compose up",
        "kubectl ",
        "helm ",
        "git push",
    ):
        assert forbidden not in build.lower()

    assert subprocess.run(["bash", "-n", str(BUILD)], check=False).returncode == 0
    for path in (PATCH, VERIFIER):
        assert (
            subprocess.run(
                [sys.executable, "-m", "py_compile", str(path)],
                check=False,
            ).returncode
            == 0
        )


def _load_transformed_kda_function(source: str, name: str, **symbols):
    namespace = {
        "FLA_CHUNK_SIZE": 64,
        "torch": SimpleNamespace(Tensor=object),
        **symbols,
    }
    exec("from __future__ import annotations\n" + source, namespace)
    return namespace[name]


def test_precomputed_kda_chunks_bypass_prepare_and_preserve_pointer_identity():
    patcher = load_patch()
    calls = []
    prepared = object()
    offsets = object()
    cumulative_g = object()
    cumulative_beta = object()

    def prepare_chunk_indices(*args):
        calls.append(("prepare", args))
        return object()

    def fused_kda_gate_chunk_cumsum(*args, **kwargs):
        calls.append(("fused", kwargs["chunk_indices"]))
        return cumulative_g, cumulative_beta

    def downstream(*args, **kwargs):
        calls.append(
            ("downstream", kwargs["chunk_indices"], kwargs["chunk_offsets"])
        )
        return "output", "state"

    function = _load_transformed_kda_function(
        patcher.KDA_CHUNK_FUSED_FWD_NEW,
        "chunk_kda_with_fused_gate_fwd",
        prepare_chunk_indices=prepare_chunk_indices,
        fused_kda_gate_chunk_cumsum=fused_kda_gate_chunk_cumsum,
        _chunk_kda_fwd_with_cumulative_g=downstream,
    )
    result = function(
        q=object(),
        k=object(),
        v=object(),
        raw_g=object(),
        raw_beta=object(),
        A_log=object(),
        g_bias=None,
        scale=1.0,
        initial_state=object(),
        output_final_state=True,
        cu_seqlens=object(),
        chunk_indices=prepared,
        chunk_offsets=offsets,
    )

    assert result == ("output", "state")
    assert calls == [
        ("fused", prepared),
        ("downstream", prepared, offsets),
    ]


def test_kda_absent_metadata_preserves_legacy_chunk_preparation():
    patcher = load_patch()
    calls = []
    prepared = object()

    def prepare_chunk_indices(cu_seqlens, chunk_size):
        calls.append(("prepare", cu_seqlens, chunk_size))
        return prepared

    def chunk_local_cumsum(*args, **kwargs):
        calls.append(("cumsum", kwargs["chunk_indices"]))
        return 2.0

    def downstream(*args, **kwargs):
        calls.append(("downstream", kwargs["chunk_indices"]))
        return "output", "state"

    cu_seqlens = object()
    function = _load_transformed_kda_function(
        patcher.KDA_CHUNK_FWD_NEW,
        "chunk_kda_fwd",
        RCP_LN2=0.5,
        prepare_chunk_indices=prepare_chunk_indices,
        chunk_local_cumsum=chunk_local_cumsum,
        _chunk_kda_fwd_with_cumulative_g=downstream,
    )
    result = function(
        q=object(),
        k=object(),
        v=object(),
        g=object(),
        beta=object(),
        scale=1.0,
        initial_state=object(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )

    assert result == ("output", "state")
    assert calls == [
        ("prepare", cu_seqlens, 64),
        ("cumsum", prepared),
        ("downstream", prepared),
    ]


def test_kda_chunk_transform_has_explicit_capture_safe_metadata_contract():
    patcher = load_patch()
    source = "\n\n".join(
        (
            patcher.KDA_CHUNK_CUMULATIVE_OLD,
            patcher.KDA_CHUNK_FWD_OLD,
            patcher.KDA_CHUNK_FUSED_FWD_OLD,
            patcher.KDA_CHUNK_PUBLIC_OLD,
            patcher.KDA_CHUNK_FUSED_PUBLIC_OLD,
        )
    )
    transformed = patcher.transform_kda_chunk(source)

    for name in (
        "_chunk_kda_fwd_with_cumulative_g",
        "chunk_kda_fwd",
        "chunk_kda_with_fused_gate_fwd",
        "chunk_kda",
        "chunk_kda_with_fused_gate",
    ):
        function = _load_transformed_kda_function(
            transformed,
            name,
            prepare_chunk_indices=lambda *_args: None,
            chunk_local_cumsum=lambda value, **_kwargs: value,
            _chunk_kda_fwd_with_cumulative_g=lambda **_kwargs: (None, None),
            fused_kda_gate_chunk_cumsum=lambda *_args, **_kwargs: (None, None),
            l2norm_fwd=lambda value: value,
            RCP_LN2=1.0,
        )
        assert "chunk_indices" in inspect.signature(function).parameters

    for name in (
        "_chunk_kda_fwd_with_cumulative_g",
        "chunk_kda_fwd",
        "chunk_kda_with_fused_gate_fwd",
        "chunk_kda",
        "chunk_kda_with_fused_gate",
    ):
        function = _load_transformed_kda_function(transformed, name)
        assert "chunk_offsets" in inspect.signature(function).parameters

    assert transformed.count(
        "if chunk_indices is None and cu_seqlens is not None:"
    ) == 2
    assert "chunk_offsets=chunk_offsets" in transformed
    for forbidden in (".tolist()", ".cpu()", "**kwargs"):
        assert forbidden not in transformed


def speculator_config(
    *,
    target_model_type: str = "glm5_next",
    draft_model_type: str = "glm5_next_mtp",
    num_speculative_tokens: int = 3,
):
    candidate = config(
        model_type=target_model_type,
        num_speculative_tokens=num_speculative_tokens,
    )
    candidate.model_config.hf_text_config.model_type = target_model_type
    candidate.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type=draft_model_type),
        architectures=["Glm5NextMTPModel"],
    )
    candidate.compilation_config = SimpleNamespace(cudagraph_mode="FULL")
    return candidate


def test_d6_red_d5_speculator_still_uses_graph_managers_and_capture():
    patcher = load_patch()
    d5 = "\n\n".join(
        (
            patcher.SPECULATOR_IMPORT_OLD,
            patcher.SPECULATOR_LOGGER_OLD,
            patcher.SPECULATOR_INIT_OLD,
            patcher.SPECULATOR_CAPTURE_OLD,
            patcher.SPECULATOR_PREFILL_OLD,
        )
    )

    assert "cudagraph_mode," in patcher.SPECULATOR_INIT_OLD
    assert patcher.SPECULATOR_CAPTURE_OLD.count(
        "cudagraph_manager.capture("
    ) == 2

    transformed = patcher.transform_speculator(d5)
    assert "GLM53_DIAGNOSTIC_SPECULATOR_EAGER" in transformed
    assert transformed.count("CUDAGraphMode.NONE") >= 2
    assert "speculator CUDA graph capture disabled" in transformed


def test_diagnostic_speculator_eager_requires_exact_glm53_mtp3_opt_in(monkeypatch):
    patcher = load_patch()
    eligible = speculator_config()

    monkeypatch.delenv("GLM53_DIAGNOSTIC_SPECULATOR_EAGER", raising=False)
    assert not patcher.is_glm53_diagnostic_speculator_eager(eligible)

    monkeypatch.setenv("GLM53_DIAGNOSTIC_SPECULATOR_EAGER", "1")
    assert patcher.is_glm53_diagnostic_speculator_eager(eligible)

    for candidate in (
        speculator_config(target_model_type="deepseek_v3"),
        speculator_config(draft_model_type="deepseek_v3"),
        speculator_config(num_speculative_tokens=5),
    ):
        assert not patcher.is_glm53_diagnostic_speculator_eager(candidate)


@pytest.mark.parametrize("value", ["", "0", "true", "01", "2"])
def test_diagnostic_speculator_eager_rejects_non_exact_values(monkeypatch, value):
    monkeypatch.setenv("GLM53_DIAGNOSTIC_SPECULATOR_EAGER", value)
    assert not load_patch().is_glm53_diagnostic_speculator_eager(
        speculator_config()
    )


def test_d6_speculator_transform_forces_both_managers_none_and_skips_capture():
    patcher = load_patch()
    transformed = patcher.transform_speculator(
        "\n\n".join(
            (
                patcher.SPECULATOR_IMPORT_OLD,
                patcher.SPECULATOR_LOGGER_OLD,
                patcher.SPECULATOR_INIT_OLD,
                patcher.SPECULATOR_CAPTURE_OLD,
                patcher.SPECULATOR_PREFILL_OLD,
            )
        )
    )

    init = transformed[
        transformed.index("    def init_cudagraph_manager(") :
        transformed.index("    def capture(")
    ]
    capture = transformed[transformed.index("    def capture(") :]
    assert init.count("cudagraph_mode = CUDAGraphMode.NONE") == 2
    assert init.index("cudagraph_mode = CUDAGraphMode.NONE") < init.index(
        "self.prefill_cudagraph_manager ="
    )
    assert "self.prefill_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE" in (
        capture
    )
    assert "self.decode_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE" in (
        capture
    )
    assert capture.index("return") < capture.index("self.last_token_indices.zero_()")
    assert "compilation_config.cudagraph_mode =" not in transformed


def _load_diagnostic_runner_helpers(patcher):
    messages = []
    syncs = []
    tensor_events = []
    rank = [0]

    class Logger:
        @staticmethod
        def warning(message, *args):
            messages.append(message % args if args else message)

    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Tensor:
        def __init__(self, values, shape=None, dtype="torch.int32", pointer=None):
            self.values = list(values)
            self.shape = shape or (len(self.values),)
            self.dtype = dtype
            self.pointer = id(self.values) if pointer is None else pointer

        def detach(self):
            return self

        def reshape(self, *_shape):
            return Tensor(
                self.values,
                (len(self.values),),
                self.dtype,
                pointer=self.pointer,
            )

        def numel(self):
            return len(self.values)

        def __getitem__(self, item):
            values = self.values[item]
            return Tensor(values if isinstance(values, list) else [values], dtype=self.dtype)

        def cpu(self):
            tensor_events.append("cpu")
            return self

        def tolist(self):
            return self.values

        def min(self):
            tensor_events.append("min")
            return Scalar(min(self.values))

        def max(self):
            tensor_events.append("max")
            return Scalar(max(self.values))

        def data_ptr(self):
            return self.pointer

    fake_torch = SimpleNamespace(
        Tensor=Tensor,
        cuda=SimpleNamespace(synchronize=lambda: syncs.append("sync")),
        distributed=SimpleNamespace(
            is_available=lambda: False,
            is_initialized=lambda: False,
            get_rank=lambda: rank[0],
        ),
    )
    namespace = {
        "init_logger": lambda _name: Logger(),
        "__name__": "d7_test_runner",
        "os": os,
        "torch": fake_torch,
    }
    exec(
        "from __future__ import annotations\nimport os\n"
        + patcher.MODEL_RUNNER_LOGGER_NEW,
        namespace,
    )
    return namespace, messages, syncs, tensor_events, rank, Tensor


def test_d7_full_trace_is_exact_opt_in_bounded_and_redacted(monkeypatch):
    patcher = load_patch()
    helpers, messages, syncs, tensor_events, rank, Tensor = (
        _load_diagnostic_runner_helpers(patcher)
    )
    monkeypatch.setenv("GLM53_SECRET_SENTINEL", "must-not-appear")

    class GDNAttentionMetadata:
        num_prefills = 1
        num_prefill_tokens = 32
        num_decodes = 0
        num_decode_tokens = 0
        num_spec_decodes = 0
        num_spec_decode_tokens = 0
        num_actual_tokens = 32
        num_reqs = 1
        spec_query_start_loc = Tensor(range(32))

    class SelectorMetadata:
        num_reqs = 1
        num_actual_tokens = 32
        num_decodes = 0
        num_prefills = 1
        num_decode_tokens = 0
        max_query_len = 32
        selector_state_slot_ids = Tensor([7])
        selector_state_is_fresh = Tensor([True], dtype="torch.bool")
        selector_num_accepted_tokens = Tensor([1])
        selector_is_prefilling = Tensor([True], dtype="torch.bool")
        block_table = Tensor(range(32), shape=(1, 32))
        slot_mapping = Tensor(range(32))

    desc = SimpleNamespace(
        cg_mode=SimpleNamespace(name="FULL"),
        num_reqs=4,
        num_tokens=32,
        max_query_len=8,
        num_active_loras=0,
    )
    kwargs = dict(
        batch_desc=desc,
        attn_metadata={"gdn": GDNAttentionMetadata(), "selector": SelectorMetadata()},
        num_reqs_actual=1,
        num_tokens_actual=32,
        max_query_len=32,
        uniform_token_count=None,
        decode_query_len=4,
        has_prefill=True,
        dummy_run=True,
        is_profile=False,
    )

    monkeypatch.delenv("GLM53_DIAGNOSTIC_FULL_TRACE", raising=False)
    helpers["_glm53_diagnostic_log_replay"](**kwargs)
    helpers["_glm53_diagnostic_sync"]("unset")
    assert messages == []
    assert syncs == []

    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "true")
    helpers["_glm53_diagnostic_log_replay"](**kwargs)
    helpers["_glm53_diagnostic_sync"]("invalid")
    assert messages == []
    assert syncs == []

    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")
    helpers["_glm53_diagnostic_log_replay"](**kwargs)
    helpers["_glm53_diagnostic_sync"]("unit")
    rendered = "\n".join(messages)
    assert "D7_TARGET_REPLAY" in rendered
    assert "D7_GDN" in rendered
    assert "D7_SELECTOR" in rendered
    assert "D7_SYNC_OK unit" in rendered
    assert "capacity=32" in rendered
    assert "values=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]" in rendered
    assert "16, 17" not in rendered
    assert "must-not-appear" not in rendered
    assert syncs == ["sync"]
    assert tensor_events

    messages.clear()
    tensor_events.clear()
    rank[0] = 1
    helpers["torch"].distributed.is_available = lambda: True
    helpers["torch"].distributed.is_initialized = lambda: True
    helpers["_glm53_diagnostic_log_replay"](**kwargs)
    assert messages == []
    assert tensor_events


def test_d7_instrumentation_wraps_only_required_boundaries():
    patcher = load_patch()
    runner = patcher.transform_model_runner(
        "\n\n".join(
            (
                patcher.MODEL_RUNNER_IMPORT_OLD,
                patcher.MODEL_RUNNER_CUDAGRAPH_IMPORT_OLD,
                patcher.MODEL_RUNNER_LOGGER_OLD,
                patcher.MODEL_RUNNER_DISPATCH_OLD,
                patcher.MODEL_RUNNER_CAPTURE_OLD,
                patcher.MODEL_RUNNER_REPLAY_OLD,
                patcher.MODEL_RUNNER_EXTRACTION_OLD,
            )
        )
    )
    assert runner.index('_glm53_diagnostic_sync("before_target_graph_replay")') < (
        runner.index("self.cudagraph_manager.run_fullgraph(batch_desc)")
    )
    assert runner.index("self.cudagraph_manager.run_fullgraph(batch_desc)") < (
        runner.index('_glm53_diagnostic_sync("after_target_graph_replay")')
    )
    pre_forward = runner.index("self.kv_connector.pre_forward(scheduler_output)")
    before_replay = runner.index(
        '_glm53_diagnostic_sync("before_target_graph_replay")'
    )
    graph_replay = runner.index("self.cudagraph_manager.run_fullgraph(batch_desc)")
    assert pre_forward < before_replay < graph_replay
    assert (
        '_glm53_diagnostic_sync("before_target_graph_replay")\n'
        "            model_output = "
        "self.cudagraph_manager.run_fullgraph(batch_desc)"
    ) in runner
    replay_log = runner.rindex("_glm53_diagnostic_log_replay(")
    assert runner.index('_glm53_diagnostic_sync("before_target_metadata_dump")') < (
        replay_log
    )
    assert replay_log < runner.index(
        '_glm53_diagnostic_sync("after_target_metadata_dump")'
    )
    assert '_glm53_diagnostic_sync("after_target_hidden_state_extraction")' in runner
    assert "GLM53_DIAGNOSTIC_FULL_TRACE" in runner
    assert "GLM53_DIAGNOSTIC_TARGET_FULL" not in runner

    speculator = patcher.transform_speculator(
        "\n\n".join(
            (
                patcher.SPECULATOR_IMPORT_OLD,
                patcher.SPECULATOR_LOGGER_OLD,
                patcher.SPECULATOR_INIT_OLD,
                patcher.SPECULATOR_CAPTURE_OLD,
                patcher.SPECULATOR_PREFILL_OLD,
            )
        )
    )
    prefill_call = speculator.index("self._prefill(")
    assert speculator.index(
        '_glm53_diagnostic_sync("before_eager_speculator_prefill")'
    ) < prefill_call
    assert prefill_call < speculator.index(
        '_glm53_diagnostic_sync("after_eager_speculator_prefill")'
    )


@dataclass(frozen=True)
class _D8Mode:
    name: str


@dataclass(frozen=True)
class _D8Descriptor:
    cg_mode: object
    num_reqs: int
    num_tokens: int
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_active_loras: int = 0


def _d8_fixture(patcher, Tensor, *, pointer=101, num_prefills=1):
    class GDNAttentionMetadata:
        num_prefills = 0
        num_prefill_tokens = 0
        num_decodes = 0
        num_decode_tokens = 0
        num_spec_decodes = 0
        num_spec_decode_tokens = 0
        num_actual_tokens = 0
        num_reqs = 0
        query_start_loc = None
        seq_lens = None

    gdn = GDNAttentionMetadata()
    gdn.num_prefills = num_prefills
    gdn.num_prefill_tokens = 4 if num_prefills else 0
    gdn.num_decodes = 0 if num_prefills else 1
    gdn.num_decode_tokens = 0 if num_prefills else 4
    gdn.num_actual_tokens = 4
    gdn.num_reqs = 1
    gdn.query_start_loc = Tensor([0, 4], pointer=pointer + 1)
    gdn.seq_lens = Tensor([4], pointer=pointer + 2)

    class GLMSelectorMetadata:
        pass

    selector = GLMSelectorMetadata()
    selector.num_reqs = 1
    selector.num_actual_tokens = 4
    selector.num_decodes = gdn.num_decodes
    selector.num_prefills = gdn.num_prefills
    selector.num_decode_tokens = gdn.num_decode_tokens
    selector.max_query_len = 4
    selector.selector_state_slot_ids = Tensor([7], pointer=pointer + 3)
    selector.selector_state_is_fresh = Tensor(
        [True], dtype="torch.bool", pointer=pointer + 4
    )
    selector.selector_num_accepted_tokens = Tensor([1], pointer=pointer + 5)
    selector.selector_is_prefilling = Tensor(
        [bool(num_prefills)], dtype="torch.bool", pointer=pointer + 6
    )
    selector.block_table = Tensor([3, 0], shape=(1, 2), pointer=pointer + 7)
    selector.slot_mapping = Tensor([9, 10, 11, 12], pointer=pointer + 8)

    desc = _D8Descriptor(
        cg_mode=_D8Mode(name="FULL"),
        num_reqs=1,
        num_tokens=4,
        max_query_len=4,
    )
    return {
        "batch_desc": desc,
        "attn_metadata": {"gdn": gdn, "selector": selector},
        "model_inputs": {
            "input_ids": Tensor([1, 2, 3, 4], pointer=pointer + 9),
            "positions": Tensor([0, 1, 2, 3], pointer=pointer + 10),
            "inputs_embeds": None,
        },
        "slot_mappings": {"layer": selector.slot_mapping},
        "num_reqs_actual": 1,
        "num_tokens_actual": 4,
        "max_query_len": 4,
        "uniform_token_count": None,
        "decode_query_len": 4,
        "has_prefill": bool(num_prefills),
    }


def test_d8_exact_key_snapshot_lookup_and_match(monkeypatch):
    patcher = load_patch()
    helpers, messages, _, _, _, Tensor = _load_diagnostic_runner_helpers(patcher)
    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")
    state = _d8_fixture(patcher, Tensor)

    helpers["_glm53_diagnostic_capture_snapshot"](**state, warmup=False)
    assert helpers["_glm53_diagnostic_compare_replay"](**state)
    assert any(message.startswith("D8_MATCH key=") for message in messages)

    messages.clear()
    wrong_key = dict(state)
    wrong_key["batch_desc"] = _D8Descriptor(
        cg_mode=state["batch_desc"].cg_mode,
        num_reqs=1,
        num_tokens=8,
        max_query_len=4,
    )
    assert not helpers["_glm53_diagnostic_compare_replay"](**wrong_key)
    assert "D8_MISMATCH field=snapshot" in messages[-1]


def test_d8_detects_pointer_and_scalar_drift(monkeypatch):
    patcher = load_patch()
    helpers, messages, _, _, _, Tensor = _load_diagnostic_runner_helpers(patcher)
    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")
    capture = _d8_fixture(patcher, Tensor)
    helpers["_glm53_diagnostic_capture_snapshot"](**capture, warmup=False)

    pointer_drift = _d8_fixture(patcher, Tensor)
    pointer_drift["batch_desc"] = capture["batch_desc"]
    pointer_drift["model_inputs"]["input_ids"].pointer = 999
    assert not helpers["_glm53_diagnostic_compare_replay"](**pointer_drift)
    assert any(
        "D8_MISMATCH field=model_inputs.input_ids.data_ptr" in message
        for message in messages
    )

    messages.clear()
    scalar_drift = _d8_fixture(patcher, Tensor, num_prefills=0)
    scalar_drift["batch_desc"] = capture["batch_desc"]
    assert not helpers["_glm53_diagnostic_compare_replay"](**scalar_drift)
    assert any(
        "D8_MISMATCH field=branch.num_prefills" in message for message in messages
    )


def test_d8_accepts_expected_live_content_changes(monkeypatch):
    patcher = load_patch()
    helpers, messages, _, _, _, Tensor = _load_diagnostic_runner_helpers(patcher)
    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")
    capture = _d8_fixture(patcher, Tensor)
    helpers["_glm53_diagnostic_capture_snapshot"](**capture, warmup=False)

    replay = _d8_fixture(patcher, Tensor)
    replay["batch_desc"] = capture["batch_desc"]
    replay["attn_metadata"]["selector"].selector_state_slot_ids.values[:] = [19]
    replay["attn_metadata"]["selector"].block_table.values[:] = [21, 0]
    replay["attn_metadata"]["selector"].slot_mapping.values[:] = [31, 32, 33, 34]
    replay["attn_metadata"]["gdn"].seq_lens.values[:] = [9]
    replay["model_inputs"]["input_ids"].values[:] = [8, 7, 6, 5]
    assert helpers["_glm53_diagnostic_compare_replay"](**replay)
    assert not any(message.startswith("D8_MISMATCH") for message in messages)


def test_d8_enforces_neutral_padded_tail(monkeypatch):
    patcher = load_patch()
    helpers, messages, _, _, _, Tensor = _load_diagnostic_runner_helpers(patcher)
    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")
    state = _d8_fixture(patcher, Tensor)
    state["batch_desc"] = _D8Descriptor(
        cg_mode=_D8Mode(name="FULL"),
        num_reqs=1,
        num_tokens=6,
        max_query_len=4,
    )
    state["num_tokens_actual"] = 6
    state["model_inputs"]["input_ids"] = Tensor(
        [1, 2, 3, 4, 0, 0], pointer=501
    )
    state["model_inputs"]["positions"] = Tensor(
        [0, 1, 2, 3, 0, 0], pointer=502
    )
    helpers["_glm53_diagnostic_capture_snapshot"](**state, warmup=False)

    state["num_tokens_actual"] = 4
    assert helpers["_glm53_diagnostic_compare_replay"](**state)
    state["model_inputs"]["input_ids"].values[-1] = 99
    assert not helpers["_glm53_diagnostic_compare_replay"](**state)
    assert any(
        "D8_MISMATCH field=model_inputs.input_ids.padded_tail" in message
        for message in messages
    )


def test_d8_missing_snapshot_fails_closed_diagnostically(monkeypatch):
    patcher = load_patch()
    helpers, messages, _, _, _, Tensor = _load_diagnostic_runner_helpers(patcher)
    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")

    assert not helpers["_glm53_diagnostic_compare_replay"](
        **_d8_fixture(patcher, Tensor)
    )
    assert messages[-1].startswith("D8_MISMATCH field=snapshot capture=")
    assert "replay=" in messages[-1]


def test_d8_is_opt_in_and_warmup_is_not_recorded(monkeypatch):
    patcher = load_patch()
    helpers, messages, _, tensor_events, _, Tensor = (
        _load_diagnostic_runner_helpers(patcher)
    )
    state = _d8_fixture(patcher, Tensor)

    monkeypatch.delenv("GLM53_DIAGNOSTIC_FULL_TRACE", raising=False)
    helpers["_glm53_diagnostic_capture_snapshot"](**state, warmup=False)
    assert helpers["_glm53_diagnostic_compare_replay"](**state)
    assert messages == []
    assert tensor_events == []

    monkeypatch.setenv("GLM53_DIAGNOSTIC_FULL_TRACE", "1")
    helpers["_glm53_diagnostic_capture_snapshot"](**state, warmup=True)
    assert not helpers["_glm53_diagnostic_compare_replay"](**state)
    assert any("D8_CAPTURE phase=warmup" in message for message in messages)
    assert any("D8_MISMATCH field=snapshot" in message for message in messages)


def test_d8_capture_and_replay_boundaries_are_instrumentation_only():
    patcher = load_patch()
    runner = patcher.transform_model_runner(
        "\n\n".join(
            (
                patcher.MODEL_RUNNER_IMPORT_OLD,
                patcher.MODEL_RUNNER_CUDAGRAPH_IMPORT_OLD,
                patcher.MODEL_RUNNER_LOGGER_OLD,
                patcher.MODEL_RUNNER_DISPATCH_OLD,
                patcher.MODEL_RUNNER_CAPTURE_OLD,
                patcher.MODEL_RUNNER_REPLAY_OLD,
                patcher.MODEL_RUNNER_EXTRACTION_OLD,
            )
        )
    )
    assert "diagnostic_capture_hook=_glm53_diagnostic_capture_snapshot" in runner
    assert "diagnostic_sync_hook=_glm53_diagnostic_sync" in runner
    assert "_glm53_diagnostic_compare_replay(" in runner

    cudagraph = patcher.transform_cudagraph_utils(
        "\n\n".join(
            (
                    patcher.CUDAGRAPH_BRANCH_IMPORT_OLD,
                    patcher.CUDAGRAPH_DESCRIPTOR_OLD,
                    patcher.CUDAGRAPH_COMPATIBILITY_SIGNATURE_OLD,
                    patcher.CUDAGRAPH_COMPATIBILITY_BODY_OLD,
                    patcher.CUDAGRAPH_MANAGER_BRANCH_FLAG_OLD,
                    patcher.CUDAGRAPH_MIXED_CANDIDATE_OLD,
                    patcher.CUDAGRAPH_DISPATCH_SIGNATURE_OLD,
                    patcher.CUDAGRAPH_COMPATIBILITY_CALL_OLD,
                    patcher.CUDAGRAPH_NONE_DESCRIPTOR_OLD,
                patcher.CUDAGRAPH_CAPTURE_SIGNATURE_OLD,
                patcher.CUDAGRAPH_CAPTURE_FORWARD_OLD,
                patcher.MODEL_CUDAGRAPH_CAPTURE_SIGNATURE_OLD,
                    patcher.MODEL_CUDAGRAPH_PREPARE_INPUTS_OLD,
                patcher.MODEL_CUDAGRAPH_CAPTURE_HOOK_OLD,
                patcher.MODEL_CUDAGRAPH_CAPTURE_SUPER_OLD,
                    patcher.PREPARE_CAPTURE_SIGNATURE_OLD,
                    patcher.PREPARE_CAPTURE_INPUT_BATCH_OLD,
                "                        model_output = model(**model_inputs)",
            )
        )
    )
    before = 'diagnostic_sync_hook("before_target_graph_capture")'
    graph = "with (\n                            collect_cuda_graph_capture_resources()"
    after = 'diagnostic_sync_hook("after_target_graph_capture")'
    assert cudagraph.index(before) < cudagraph.index(graph) < cudagraph.index(after)
    assert "model(**model_inputs)" in cudagraph


def test_d9_red_shape_only_full_key_crosses_spec_decode_and_prefill_branches():
    shape_only_spec_capture = _D8Descriptor(
        cg_mode=_D8Mode(name="FULL"),
        num_reqs=4,
        num_tokens=20,
        max_query_len=None,
    )
    shape_only_prefill_replay = _D8Descriptor(
        cg_mode=_D8Mode(name="FULL"),
        num_reqs=4,
        num_tokens=20,
        max_query_len=None,
    )

    assert shape_only_spec_capture == shape_only_prefill_replay


def test_d9_full_graph_branch_identity_is_exact_and_missing_graph_fails_closed():
    patcher = load_patch()
    branch = patcher.TargetExecutionBranch

    assert not patcher.full_graph_execution_branches_compatible(
        branch.SPEC_DECODE,
        branch.PREFILL,
        branch_specialized=True,
    )
    assert patcher.full_graph_execution_branches_compatible(
        branch.PREFILL,
        branch.PREFILL,
        branch_specialized=True,
    )
    assert patcher.full_graph_execution_branches_compatible(
        branch.SPEC_DECODE,
        branch.SPEC_DECODE,
        branch_specialized=True,
    )
    assert not patcher.full_graph_execution_branches_compatible(
        branch.UNSPECIFIED,
        branch.PREFILL,
        branch_specialized=True,
    )


def test_d9_runtime_branch_comes_from_prefill_and_spec_membership():
    patcher = load_patch()
    branch = patcher.TargetExecutionBranch

    assert (
        patcher.derive_target_execution_branch(
            has_prefill=True,
            has_spec_decode=True,
        )
        is branch.PREFILL
    )
    assert (
        patcher.derive_target_execution_branch(
            has_prefill=False,
            has_spec_decode=True,
        )
        is branch.SPEC_DECODE
    )
    assert (
        patcher.derive_target_execution_branch(
            has_prefill=False,
            has_spec_decode=False,
        )
        is branch.DECODE
    )


def test_d9_non_specialized_graphs_keep_unspecified_wildcard_compatibility():
    patcher = load_patch()
    branch = patcher.TargetExecutionBranch

    for runtime_branch in (
        branch.PREFILL,
        branch.SPEC_DECODE,
        branch.DECODE,
    ):
        assert patcher.full_graph_execution_branches_compatible(
            branch.UNSPECIFIED,
            runtime_branch,
            branch_specialized=False,
        )


def test_d9_transforms_branch_specialize_full_capture_and_runtime_dispatch():
    patcher = load_patch()
    transformed = patcher.transform_cudagraph_utils(
        "\n\n".join(
            (
                patcher.CUDAGRAPH_BRANCH_IMPORT_OLD,
                patcher.CUDAGRAPH_DESCRIPTOR_OLD,
                patcher.CUDAGRAPH_COMPATIBILITY_SIGNATURE_OLD,
                patcher.CUDAGRAPH_COMPATIBILITY_BODY_OLD,
                patcher.CUDAGRAPH_MANAGER_BRANCH_FLAG_OLD,
                patcher.CUDAGRAPH_MIXED_CANDIDATE_OLD,
                patcher.CUDAGRAPH_DISPATCH_SIGNATURE_OLD,
                patcher.CUDAGRAPH_COMPATIBILITY_CALL_OLD,
                patcher.CUDAGRAPH_NONE_DESCRIPTOR_OLD,
                patcher.CUDAGRAPH_CAPTURE_SIGNATURE_OLD,
                patcher.CUDAGRAPH_CAPTURE_FORWARD_OLD,
                patcher.MODEL_CUDAGRAPH_CAPTURE_SIGNATURE_OLD,
                patcher.MODEL_CUDAGRAPH_PREPARE_INPUTS_OLD,
                patcher.MODEL_CUDAGRAPH_CAPTURE_HOOK_OLD,
                patcher.MODEL_CUDAGRAPH_CAPTURE_SUPER_OLD,
                patcher.PREPARE_CAPTURE_SIGNATURE_OLD,
                patcher.PREPARE_CAPTURE_INPUT_BATCH_OLD,
            )
        )
    )

    assert "class TargetExecutionBranch(Enum):" in transformed
    assert "target_execution_branch: TargetExecutionBranch" in transformed
    assert "branch_specialized=self._branch_specialized_full_graphs" in transformed
    assert "for target_execution_branch in target_execution_branches:" in transformed
    assert "TargetExecutionBranch.PREFILL" in transformed
    assert "TargetExecutionBranch.SPEC_DECODE" in transformed
    assert "TargetExecutionBranch.DECODE" in transformed
    assert "input_batch.is_prefilling_np.fill(True)" in transformed
    assert "target_execution_branch=desc.target_execution_branch" in transformed


def test_d9_gdn_prefill_capture_omits_speculative_dummy_metadata():
    patcher = load_patch()
    assert "bool(is_prefilling.any())" in patcher.GDN_CAPTURE_GATED
    assert "return self.build(0, m, None, None)" in patcher.GDN_CAPTURE_GATED


def test_d9_model_runner_dispatch_passes_authoritative_branch_membership():
    patcher = load_patch()
    transformed = patcher.transform_model_runner(
        "\n\n".join(
            (
                patcher.MODEL_RUNNER_IMPORT_OLD,
                patcher.MODEL_RUNNER_CUDAGRAPH_IMPORT_OLD,
                patcher.MODEL_RUNNER_LOGGER_OLD,
                patcher.MODEL_RUNNER_DISPATCH_OLD,
                patcher.MODEL_RUNNER_CAPTURE_OLD,
                patcher.MODEL_RUNNER_REPLAY_OLD,
                patcher.MODEL_RUNNER_EXTRACTION_OLD,
            )
        )
    )

    assert "derive_target_execution_branch(" in transformed
    assert "has_prefill=bool(batch_req_state and batch_req_state.has_prefill)" in (
        transformed
    )
    assert "has_spec_decode=bool(scheduler_output.scheduled_spec_decode_tokens)" in (
        transformed
    )
    assert "target_execution_branch=target_execution_branch" in transformed
