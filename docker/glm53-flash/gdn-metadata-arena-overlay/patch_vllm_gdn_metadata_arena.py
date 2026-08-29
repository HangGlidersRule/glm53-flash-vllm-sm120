#!/usr/bin/env python3
"""Install scheduler-bounded persistent storage for GDN metadata."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

FLA_CHUNK_SIZE = 64
CAUSAL_CONV_BLOCK_M = 8
MIN_CAUSAL_CONV_PROGRAMS = 1024
GDN_RELATIVE = Path("vllm/v1/attention/backends/gdn_attn.py")
BEFORE_SHA256 = "9472b9f5c08345d030cd492c9e5aff13c56f130b3abcac82483cd83d924fac49"
AFTER_SHA256 = "31a3e760bf086712862469917bd23355e04ec402b7dfb793ae8e5cb45d9b8276"


@dataclass(frozen=True)
class ArenaCapacities:
    request_rows: int
    token_rows: int
    query_start_rows: int
    state_width: int
    chunk_rows: int
    conv_program_rows: int

    def require_fits(self, *, num_reqs: int, num_tokens: int) -> None:
        if num_reqs > self.request_rows:
            raise ValueError(
                f"GDN metadata request capacity {self.request_rows} "
                f"is smaller than {num_reqs}"
            )
        if num_tokens > self.token_rows:
            raise ValueError(
                f"GDN metadata token capacity {self.token_rows} "
                f"is smaller than {num_tokens}"
            )


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def arena_capacities(
    *,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    num_spec: int,
) -> ArenaCapacities:
    if max_num_seqs <= 0:
        raise ValueError("max_num_seqs must be positive")
    if max_num_batched_tokens <= 0:
        raise ValueError("max_num_batched_tokens must be positive")
    if num_spec < 0:
        raise ValueError("num_spec must be non-negative")

    # Per-sequence ceiling can add at most one partially occupied row per
    # request. Keeping the full request count is a simple, safe upper bound.
    chunk_rows = (
        _ceil_div(max_num_batched_tokens, FLA_CHUNK_SIZE) + max_num_seqs
    )
    conv_work_rows = (
        _ceil_div(max_num_batched_tokens, CAUSAL_CONV_BLOCK_M) + max_num_seqs
    )
    conv_program_rows = 2 * max(MIN_CAUSAL_CONV_PROGRAMS, conv_work_rows)
    return ArenaCapacities(
        request_rows=max_num_seqs,
        token_rows=max_num_batched_tokens,
        query_start_rows=max_num_seqs + 1,
        state_width=num_spec + 1,
        chunk_rows=chunk_rows,
        conv_program_rows=conv_program_rows,
    )


ARENA_CLASS = """\
class _PersistentGDNMetadataArena:
    \"\"\"Fixed-address metadata storage bounded by scheduler maxima.\"\"\"

    def __init__(
        self,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        num_spec: int,
        device: torch.device,
    ) -> None:
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("GDN metadata arena capacities must be positive")
        self.request_rows = max_num_seqs
        self.token_rows = max_num_batched_tokens
        self.query_start_rows = max_num_seqs + 1
        self.state_width = num_spec + 1
        self.chunk_rows = (
            (max_num_batched_tokens + 63) // 64 + max_num_seqs
        )
        conv_work_rows = (
            (max_num_batched_tokens + 7) // 8 + max_num_seqs
        )
        self.conv_program_rows = 2 * max(1024, conv_work_rows)

        self.query_start_loc = torch.empty(
            self.query_start_rows, dtype=torch.int32, device=device
        )
        self.seq_lens = torch.empty(
            self.request_rows, dtype=torch.int32, device=device
        )
        self.state_indices = torch.empty(
            (self.request_rows, self.state_width),
            dtype=torch.int32,
            device=device,
        )
        self.has_initial_state = torch.empty(
            self.request_rows, dtype=torch.bool, device=device
        )
        self.chunk_indices = torch.empty(
            (self.chunk_rows, 2), dtype=torch.int32, device=device
        )
        self.chunk_offsets = torch.empty(
            self.query_start_rows, dtype=torch.int32, device=device
        )
        self.batch_ptr = torch.full(
            (self.conv_program_rows,),
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )
        self.token_chunk_offset_ptr = torch.full(
            (self.conv_program_rows,),
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )
        self.spec_sequence_masks = torch.empty(
            self.request_rows, dtype=torch.bool, device=device
        )
        self.num_accepted_tokens = torch.empty(
            self.request_rows, dtype=torch.int32, device=device
        )
        self.spec_query_start_loc = torch.empty_like(self.query_start_loc)
        self.non_spec_query_start_loc = torch.empty_like(self.query_start_loc)
        self.spec_state_indices = torch.empty_like(self.state_indices)
        self.non_spec_state_indices = torch.empty(
            self.request_rows, dtype=torch.int32, device=device
        )
        self.spec_token_indices = torch.empty(
            self.token_rows, dtype=torch.int32, device=device
        )
        self.non_spec_token_indices = torch.empty_like(self.spec_token_indices)

        pin = device.type == "cuda"
        self._conv_batch_cpu = torch.empty(
            self.conv_program_rows, dtype=torch.int32, pin_memory=pin
        )
        self._conv_offset_cpu = torch.empty_like(
            self._conv_batch_cpu, pin_memory=pin
        )
        self._conv_nums_cpu = torch.empty(
            self.request_rows, dtype=torch.int32, pin_memory=pin
        )
        self.nums_dict = {
            8: {
                "nums": self._conv_nums_cpu,
                "tot": 0,
                "mlist": self._conv_batch_cpu,
                "mlist_len": 0,
                "offsetlist": self._conv_offset_cpu,
                "batch_ptr": self.batch_ptr,
                "token_chunk_offset_ptr": self.token_chunk_offset_ptr,
            }
        }

    def require_fits(self, *, num_reqs: int, num_tokens: int) -> None:
        if num_reqs > self.request_rows:
            raise ValueError(
                f"GDN metadata request capacity {self.request_rows} "
                f"is smaller than {num_reqs}"
            )
        if num_tokens > self.token_rows:
            raise ValueError(
                f"GDN metadata token capacity {self.token_rows} "
                f"is smaller than {num_tokens}"
            )

    @staticmethod
    def stage(
        storage: torch.Tensor,
        value: torch.Tensor,
        *,
        fill: int | bool | None = None,
    ) -> torch.Tensor:
        rows = value.shape[0]
        if rows > storage.shape[0]:
            raise ValueError("GDN metadata arena staging capacity exceeded")
        storage[:rows].copy_(value, non_blocking=True)
        if fill is not None and rows < storage.shape[0]:
            storage[rows:].fill_(fill)
        return storage[:rows]

    def stage_causal_conv(
        self, query_start_loc_cpu: torch.Tensor
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        \"\"\"Populate causal-conv launch maps without allocating GPU tensors.\"\"\"
        num_reqs = query_start_loc_cpu.numel() - 1
        if num_reqs > self.request_rows:
            raise ValueError("GDN causal-conv request capacity exceeded")
        total_programs = 0
        for request_idx in range(num_reqs):
            seq_len = int(
                query_start_loc_cpu[request_idx + 1]
                - query_start_loc_cpu[request_idx]
            )
            num_programs = (seq_len + 7) // 8
            self._conv_nums_cpu[request_idx] = num_programs
            end = total_programs + num_programs
            if end > self.conv_program_rows:
                raise ValueError("GDN causal-conv program capacity exceeded")
            self._conv_batch_cpu[total_programs:end].fill_(request_idx)
            if num_programs:
                torch.arange(
                    num_programs,
                    dtype=torch.int32,
                    out=self._conv_offset_cpu[total_programs:end],
                )
            total_programs = end
        self.batch_ptr.fill_(NULL_BLOCK_ID)
        self.token_chunk_offset_ptr.fill_(NULL_BLOCK_ID)
        self.batch_ptr[:total_programs].copy_(
            self._conv_batch_cpu[:total_programs], non_blocking=True
        )
        self.token_chunk_offset_ptr[:total_programs].copy_(
            self._conv_offset_cpu[:total_programs], non_blocking=True
        )
        entry = self.nums_dict[8]
        entry["tot"] = total_programs
        entry["mlist_len"] = total_programs
        return self.nums_dict, self.batch_ptr, self.token_chunk_offset_ptr
"""

ARENA_INIT_OLD = """\
        self.num_accepted_tokens: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
"""

ARENA_INIT_REPLACEMENT = ARENA_INIT_OLD + """\
        self.arena = _PersistentGDNMetadataArena(
            max_num_seqs=self.vllm_config.scheduler_config.max_num_seqs,
            max_num_batched_tokens=(
                self.vllm_config.scheduler_config.max_num_batched_tokens
            ),
            num_spec=self.num_spec,
            device=device,
        )
"""
ARENA_INIT_NEW = ARENA_CLASS + ARENA_INIT_REPLACEMENT

BUILD_PROLOGUE_OLD = """\
        m = common_attn_metadata

        query_start_loc = m.query_start_loc
"""
BUILD_PROLOGUE_NEW = """\
        m = common_attn_metadata
        self.arena.require_fits(
            num_reqs=m.num_reqs,
            num_tokens=m.num_actual_tokens,
        )

        query_start_loc = self.arena.stage(
            self.arena.query_start_loc, m.query_start_loc
        )
        self.arena.stage(self.arena.seq_lens, m.seq_lens)
"""

SPEC_MASK_OLD = """\
                spec_sequence_masks = async_tensor_h2d(
                    spec_sequence_masks_cpu, device=query_start_loc.device
                )
"""
SPEC_MASK_NEW = """\
                spec_sequence_masks = self.arena.stage(
                    self.arena.spec_sequence_masks,
                    spec_sequence_masks_cpu.to(
                        device=query_start_loc.device, non_blocking=True
                    ),
                    fill=False,
                )
"""

CHUNK_COPY_OLD = """\
        return (
            async_tensor_h2d(
                prepare_chunk_indices(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                device=device,
            ),
            async_tensor_h2d(
                prepare_chunk_offsets(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                device=device,
            ),
        )
"""
CHUNK_COPY_NEW = """\
        prepared_chunk_indices = prepare_chunk_indices(
            prefill_query_start_loc_cpu, FLA_CHUNK_SIZE
        )
        prepared_chunk_offsets = prepare_chunk_offsets(
            prefill_query_start_loc_cpu, FLA_CHUNK_SIZE
        )
        return (
            self.arena.stage(self.arena.chunk_indices, prepared_chunk_indices),
            self.arena.stage(self.arena.chunk_offsets, prepared_chunk_offsets),
        )
"""

CAUSAL_OLD = """\
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )
            )
"""
CAUSAL_NEW = """\
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                self.arena.stage_causal_conv(non_spec_query_start_loc_cpu)
            )
"""

PREFILL_STAGE_OLD = """\
        # Function code counted on either presency non-spec decode or spec decode,
"""
PREFILL_STAGE_NEW = """\
        if prefill_query_start_loc is not None:
            prefill_query_start_loc = self.arena.stage(
                self.arena.query_start_loc, prefill_query_start_loc
            )
        if prefill_state_indices is not None:
            state_storage = (
                self.arena.state_indices
                if prefill_state_indices.ndim == 2
                else self.arena.non_spec_state_indices
            )
            prefill_state_indices = self.arena.stage(
                state_storage, prefill_state_indices
            )
        if prefill_has_initial_state is not None:
            prefill_has_initial_state = self.arena.stage(
                self.arena.has_initial_state,
                prefill_has_initial_state,
                fill=False,
            )

        # Function code counted on either presency non-spec decode or spec decode,
"""

BUILD_NEW = "\n".join(
    (
        """\
        storage[:rows].copy_(value, non_blocking=True)
""",
        BUILD_PROLOGUE_NEW,
        SPEC_MASK_NEW,
        CHUNK_COPY_NEW,
        CAUSAL_NEW,
        PREFILL_STAGE_NEW,
    )
)

REPLACEMENTS = (
    (ARENA_INIT_OLD, ARENA_INIT_REPLACEMENT),
    (BUILD_PROLOGUE_OLD, BUILD_PROLOGUE_NEW),
    (SPEC_MASK_OLD, SPEC_MASK_NEW),
    (CHUNK_COPY_OLD, CHUNK_COPY_NEW),
    (CAUSAL_OLD, CAUSAL_NEW),
    (PREFILL_STAGE_OLD, PREFILL_STAGE_NEW),
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patched_text(text: str) -> str:
    metadata_anchor = "\n\nclass GDNAttentionMetadataBuilder"
    if text.count(metadata_anchor) != 1:
        raise RuntimeError("GDN metadata arena class anchor is not unique")
    text = text.replace(metadata_anchor, "\n\n" + ARENA_CLASS + metadata_anchor)
    for old, new in REPLACEMENTS:
        if text.count(old) != 1:
            raise RuntimeError("GDN metadata arena patch anchor is not unique")
        text = text.replace(old, new)
    return text


def patch(root: Path) -> str:
    source = root / GDN_RELATIVE
    if not source.is_file():
        raise RuntimeError(f"missing vLLM source: {source}")
    before = source.read_bytes()
    actual = _digest(before)
    if actual != BEFORE_SHA256:
        raise RuntimeError(
            f"unexpected {GDN_RELATIVE} sha256 {actual}; expected {BEFORE_SHA256}"
        )
    source.write_text(patched_text(before.decode()))
    after = _digest(source.read_bytes())
    if AFTER_SHA256 != "TO_BE_COMPUTED" and after != AFTER_SHA256:
        raise RuntimeError(
            f"unexpected patched {GDN_RELATIVE} sha256 {after}; "
            f"expected {AFTER_SHA256}"
        )
    return after


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(f"{GDN_RELATIVE}={patch(args.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
