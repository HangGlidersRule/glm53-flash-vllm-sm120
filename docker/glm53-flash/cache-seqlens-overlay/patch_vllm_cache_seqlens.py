#!/usr/bin/env python3
"""Keep B12X cache sequence lengths request-shaped at the adapter boundary."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RELATIVE = Path("vllm/v1/attention/backends/mla/b12x_mla_sparse.py")
BEFORE_SHA256 = "519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914"

REPLACEMENTS = (
    (
        """\
import numpy as np
import torch
""",
        """\
import torch
""",
    ),
    (
        """\
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
""",
        "",
    ),
    (
        """\
    return int(kv_cache.stride(0)) // record_width


class B12xMLASparseBackend(AttentionBackend):
""",
        """\
    return int(kv_cache.stride(0)) // record_width


def _request_cache_seq_lens(
    attn_metadata: "B12xMLASparseMetadata",
    *,
    max_seqs: int,
) -> torch.Tensor:
    # B12X Caps.max_batch is request metadata capacity. Query rows may be
    # token-shaped for chunked prefill and autotune, but cache sequence lengths
    # remain one value per (possibly padded graph) request.
    num_reqs = int(attn_metadata.num_reqs)
    if not 0 <= num_reqs <= int(max_seqs):
        raise ValueError(
            "B12X cache sequence-length request rows exceed capacity: "
            f"rows={num_reqs}, capacity={max_seqs}"
        )
    seq_lens = attn_metadata.seq_lens
    if seq_lens.ndim != 1 or int(seq_lens.numel()) < num_reqs:
        raise ValueError(
            "B12X cache sequence lengths must be a request vector covering "
            f"{num_reqs} rows, got shape={tuple(seq_lens.shape)}"
        )
    return seq_lens[:num_reqs].contiguous()


class B12xMLASparseBackend(AttentionBackend):
""",
    ),
    (
        """\
    cp_kv_cache_interleave_size: int = 1
    cache_seq_lens_per_token: torch.Tensor | None = None
    selector_state_slot_ids: torch.Tensor | None = None
""",
        """\
    cp_kv_cache_interleave_size: int = 1
    selector_state_slot_ids: torch.Tensor | None = None
""",
    ),
    (
        """\
        scheduler_config = vllm_config.scheduler_config
        max_tokens = scheduler_config.max_num_batched_tokens
        self.cache_seq_lens_per_token_buffer = torch.empty(
            (max_tokens,), dtype=torch.int32, device=device
        )
        if self.requires_glm_next_selector_metadata:
""",
        """\
        scheduler_config = vllm_config.scheduler_config
        if self.requires_glm_next_selector_metadata:
""",
    ),
    (
        """\
        if common.max_query_len <= 1 and num_tokens == common.num_reqs:
            per_token_lens = seq_lens[:num_tokens]
        elif not use_dcp and common.positions is not None:
            per_token_lens = common.positions[:num_tokens].to(torch.int32) + 1
        else:
            starts = np.asarray(common.query_start_loc_cpu, dtype=np.int32)
            query_lens = np.diff(starts)
            seq_lens_cpu_source = (
                common.seq_lens_cpu_upper_bound
                if common.seq_lens_cpu_upper_bound is not None
                else common.seq_lens_cpu
            )
            seq_lens_cpu = seq_lens_cpu_source.numpy().astype(np.int32, copy=False)
            host_lens = np.zeros((num_tokens,), dtype=np.int32)
            for req_id, query_len in enumerate(query_lens):
                if query_len <= 0:
                    continue
                start = int(starts[req_id])
                end = int(starts[req_id + 1])
                context_len = int(seq_lens_cpu[req_id]) - int(query_len)
                request_lens = torch.arange(
                    context_len + 1,
                    context_len + int(query_len) + 1,
                    dtype=torch.int32,
                )
                if use_dcp:
                    request_lens = get_dcp_local_seq_lens(
                        request_lens,
                        self.dcp_world_size,
                        self.dcp_rank,
                        self.cp_kv_cache_interleave_size,
                    )
                host_lens[start:end] = request_lens.numpy()
            host_tensor = torch.from_numpy(host_lens).pin_memory()
            self.cache_seq_lens_per_token_buffer[:num_tokens].copy_(
                host_tensor, non_blocking=True
            )
            per_token_lens = self.cache_seq_lens_per_token_buffer[:num_tokens]

        metadata.cache_seq_lens_per_token = per_token_lens
        if metadata.num_prefills:
""",
        """\
        if metadata.num_prefills:
""",
    ),
    (
        """\
        cache_seq_lens = attn_metadata.cache_seq_lens_per_token
        assert cache_seq_lens is not None
        cache_seq_lens = cache_seq_lens[:num_tokens].contiguous()
        binding = plan.bind(
""",
        """\
        cache_seq_lens = _request_cache_seq_lens(
            attn_metadata,
            max_seqs=self._max_seqs,
        )
        binding = plan.bind(
""",
    ),
)


def patch(root: Path) -> str:
    path = root / RELATIVE
    before = path.read_bytes()
    actual = hashlib.sha256(before).hexdigest()
    if actual != BEFORE_SHA256:
        raise RuntimeError(f"{RELATIVE} sha256 {actual}, expected {BEFORE_SHA256}")
    text = before.decode()
    for old, new in REPLACEMENTS:
        if text.count(old) != 1:
            raise RuntimeError(f"cache-seqlens patch anchor is not unique: {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    args = parser.parse_args()
    print(patch(args.source_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
