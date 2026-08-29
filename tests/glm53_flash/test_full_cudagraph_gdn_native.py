from __future__ import annotations

import types
from types import SimpleNamespace

try:
    import pytest
except ImportError:
    pytest = None

try:
    import torch
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn as gdn
    from vllm.v1.attention.backends.mla import b12x_mla_sparse
except ImportError:
    if pytest is None:
        raise
    pytest.skip("native vLLM runtime is unavailable", allow_module_level=True)


def _mixed_metadata(query_lens: list[int]):
    query_lens_cpu = torch.tensor(query_lens, dtype=torch.int32)
    query_start_loc_cpu = torch.cat(
        (torch.zeros(1, dtype=torch.int32), query_lens_cpu.cumsum(0))
    )
    seq_lens_cpu = torch.tensor(
        [128 if query_len == 1 else query_len for query_len in query_lens],
        dtype=torch.int32,
    )
    num_tokens = int(query_start_loc_cpu[-1])
    return backend.CommonAttentionMetadata(
        query_start_loc=query_start_loc_cpu.cuda(),
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens_cpu.cuda(),
        num_reqs=len(query_lens),
        num_actual_tokens=num_tokens,
        max_query_len=max(query_lens),
        max_seq_len=int(seq_lens_cpu.max()),
        block_table_tensor=torch.zeros(
            (len(query_lens), 1), dtype=torch.int32, device="cuda"
        ),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64, device="cuda"),
        is_prefilling=torch.tensor(
            [query_len != 1 for query_len in query_lens],
            dtype=torch.bool,
        ),
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        _seq_lens_cpu=seq_lens_cpu,
    )


def _builder():
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder.use_spec_decode = False
    builder.num_spec = 0
    builder.use_full_cuda_graph = True
    builder.decode_cudagraph_max_bs = 32
    builder.gdn_prefill_backend = "triton"
    builder._get_state_indices = types.MethodType(
        lambda self, block_table, seq_lens, num_reqs: torch.arange(
            num_reqs, dtype=torch.int32, device=seq_lens.device
        ).view(num_reqs, 1),
        builder,
    )
    return builder


def _config(*, model_type: str = "glm5_next"):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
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
        ),
        attention_config=SimpleNamespace(backend=SimpleNamespace(name="B12X")),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            decode_context_parallel_size=4,
            cp_kv_cache_interleave_size=4,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=4096,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )


def _capture_contract_builder(*, model_type: str = "glm5_next"):
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder.vllm_config = _config(model_type=model_type)
    builder.decode_cudagraph_max_bs = 16

    def require_fits(*, num_reqs: int, num_tokens: int):
        if num_reqs > 4:
            raise ValueError("GDN metadata request capacity 4 is smaller than 5")
        if num_tokens > 4096:
            raise ValueError("GDN metadata token capacity 4096 is smaller than 4097")

    builder.arena = SimpleNamespace(
        request_rows=4,
        token_rows=4096,
        num_accepted_tokens=torch.empty(4, dtype=torch.int32),
        require_fits=require_fits,
    )
    calls = []
    builder.build = types.MethodType(
        lambda self, prefix, metadata, accepted, draft_cpu: calls.append(
            (prefix, metadata, accepted, draft_cpu)
        )
        or metadata,
        builder,
    )
    return builder, calls


def _capture_metadata(
    *,
    num_reqs: int,
    num_tokens: int,
    query_start_loc: list[int] | None = None,
):
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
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


def test_glm_decode_and_mtp3_mixed_capture_use_fixed_arena_capacities():
    builder, calls = _capture_contract_builder()
    decode = _capture_metadata(num_reqs=4, num_tokens=4)
    mixed = _capture_metadata(
        num_reqs=4,
        num_tokens=32,
        query_start_loc=[0, 1, 9, 17, 32],
    )

    assert builder.build_for_cudagraph_capture(decode) is decode
    assert builder.build_for_cudagraph_capture(mixed) is mixed
    assert len(calls) == 2


def test_glm_capture_capacity_boundaries_fail_closed():
    builder, _ = _capture_contract_builder()
    builder.build_for_cudagraph_capture(
        _capture_metadata(num_reqs=4, num_tokens=4096)
    )

    with pytest.raises(ValueError, match="request capacity"):
        builder.build_for_cudagraph_capture(
            _capture_metadata(num_reqs=5, num_tokens=32)
        )
    with pytest.raises(ValueError, match="token capacity"):
        builder.build_for_cudagraph_capture(
            _capture_metadata(num_reqs=4, num_tokens=4097)
        )


def test_non_glm_capture_retains_decode_only_assertion():
    builder, _ = _capture_contract_builder(model_type="deepseek_v3")

    with pytest.raises(AssertionError, match="decode-only"):
        builder.build_for_cudagraph_capture(
            _capture_metadata(num_reqs=4, num_tokens=32)
        )


def test_selected_glm_builders_remain_fail_closed():
    assert gdn.GDNAttentionMetadataBuilder.get_cudagraph_support(
        None, None
    ) is backend.AttentionCGSupport.UNIFORM_BATCH
    assert b12x_mla_sparse.B12xGLM5NextMLASparseMetadataBuilder.get_cudagraph_support(
        None, None
    ) is backend.AttentionCGSupport.UNIFORM_BATCH


def test_gdn_mixed_prefill_metadata_exposes_unstable_capture_addresses():
    builder = _builder()

    first = builder.build(0, _mixed_metadata([1, 3]))
    second = builder.build(0, _mixed_metadata([1, 5]))

    assert first.num_decodes == second.num_decodes == 1
    assert first.num_prefills == second.num_prefills == 1
    changing_addresses = []
    for field in (
        "chunk_indices",
        "chunk_offsets",
        "batch_ptr",
        "token_chunk_offset_ptr",
    ):
        first_tensor = getattr(first, field)
        second_tensor = getattr(second, field)
        assert first_tensor is not None and second_tensor is not None
        if first_tensor.data_ptr() != second_tensor.data_ptr():
            changing_addresses.append(field)
    assert "chunk_indices" in changing_addresses
    assert first.prefill_query_start_loc is not None
    assert second.prefill_query_start_loc is not None
    assert first.prefill_query_start_loc.data_ptr() != (
        second.prefill_query_start_loc.data_ptr()
    ), "mixed-prefill query starts unexpectedly reused one capture address"


if __name__ == "__main__":
    test_glm_decode_and_mtp3_mixed_capture_use_fixed_arena_capacities()
    test_glm_capture_capacity_boundaries_fail_closed()
    test_non_glm_capture_retains_decode_only_assertion()
    test_selected_glm_builders_remain_fail_closed()
    test_gdn_mixed_prefill_metadata_exposes_unstable_capture_addresses()
