#!/usr/bin/env python3
"""Install fixed-address, vectorized GLM pooled-selector workspaces."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

POOLED_INDEXER_RELATIVE = Path(
    "vllm/models/glm5next/nvidia/pooled_indexer.py"
)
BEFORE_SHA256 = "aa7fd29b202c0925bead38c65e9553bfa4167d2e05c82766636558454305859e"
AFTER_SHA256 = "4b51f685e1d93afec74d52767453401a0ab07031ff84bf4e8e8c9d469ad510c3"

IMPORT_OLD = (
    "from vllm.compilation.breakable_cudagraph import eager_break_during_capture\n"
)
CLASS_ANCHOR = "class Glm5NextPooledIndexer(nn.Module):\n"


ARENA_CLASS = """\
class _PersistentPooledSelectorArena:
    \"\"\"Fixed-address selector metadata and workspaces.\"\"\"

    def __init__(
        self,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        pool_table_width: int,
        device: torch.device,
    ) -> None:
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("GLM selector arena capacities must be positive")
        if pool_table_width <= 0:
            raise ValueError("GLM selector pool-table width must be positive")
        self.request_rows = max_num_seqs
        self.token_rows = max_num_batched_tokens
        self.pool_table_width = pool_table_width

        self.request_block_table = torch.empty(
            (max_num_seqs, pool_table_width),
            dtype=torch.int32,
            device=device,
        )
        self.token_block_table = torch.empty(
            (max_num_batched_tokens, pool_table_width),
            dtype=torch.int32,
            device=device,
        )
        self.pool_seq_lens = torch.empty(
            max_num_batched_tokens, dtype=torch.int32, device=device
        )
        self.pool_scores = torch.empty(
            (max_num_batched_tokens, 512),
            dtype=torch.float32,
            device=device,
        )
        self.pool_seq_starts = torch.zeros(
            max_num_batched_tokens, dtype=torch.int32, device=device
        )
        self.gather_cu_seq_lens = torch.zeros(
            (max_num_seqs, 2), dtype=torch.int32, device=device
        )
        self.row_request_ids = torch.empty(
            max_num_batched_tokens, dtype=torch.int32, device=device
        )
        self.query_start_loc = torch.empty(
            max_num_seqs + 1, dtype=torch.int32, device=device
        )
        self.prefill_row_starts = torch.empty(
            max_num_seqs, dtype=torch.int32, device=device
        )
        self.prefill_row_ends = torch.empty_like(self.prefill_row_starts)
        self.prefill_request_ids = torch.empty_like(self.prefill_row_starts)
        self.prefill_valid = torch.empty(
            max_num_seqs, dtype=torch.bool, device=device
        )
        self._request_arange = torch.arange(
            max_num_seqs, dtype=torch.int32, device=device
        )

    def require_fits(
        self,
        *,
        num_reqs: int,
        num_tokens: int,
        pool_table_width: int,
    ) -> None:
        if num_reqs > self.request_rows:
            raise ValueError("GLM selector request capacity exceeded")
        if num_tokens > self.token_rows:
            raise ValueError("GLM selector token capacity exceeded")
        if pool_table_width != self.pool_table_width:
            raise ValueError("GLM selector pool-table geometry changed")

    def stage_replay_metadata(
        self,
        *,
        query_start_loc: torch.Tensor,
        req_id_per_token: torch.Tensor,
        num_reqs: int,
        num_decodes: int,
        live_rows: int,
    ) -> None:
        self.query_start_loc[: num_reqs + 1].copy_(
            query_start_loc[: num_reqs + 1]
        )
        self.row_request_ids[:live_rows].copy_(req_id_per_token[:live_rows])
        num_prefills = num_reqs - num_decodes
        self.prefill_row_starts[:num_prefills].copy_(
            query_start_loc[num_decodes:num_reqs]
        )
        self.prefill_row_ends[:num_prefills].copy_(
            query_start_loc[num_decodes + 1 : num_reqs + 1]
        )
        self.prefill_request_ids[:num_prefills].copy_(
            self._request_arange[num_decodes:num_reqs]
        )
        self.prefill_valid.fill_(False)
        self.prefill_valid[:num_prefills].fill_(True)
"""

INIT_WORKSPACE_OLD = """\
        self.register_buffer(
            "_pool_seq_lens",
            torch.empty(self.max_tokens, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_pool_scores",
            torch.empty(
                (self.max_tokens, _POOL_TOPK),
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_pool_seq_starts",
            torch.zeros(self.max_tokens, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_gather_cu_seq_lens",
            torch.zeros((self.max_seqs, 2), dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_pool_block_table",
            torch.empty((self.max_seqs, 1), dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_decode_block_table",
            torch.empty(
                (self.max_tokens, 1),
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
"""

INIT_WORKSPACE_NEW = """\
        self._selector_arena: _PersistentPooledSelectorArena | None = None
"""

BIND_OLD = """\
        pool_table_width = parent_table_width * subpages
        device = main_cache.device
        self._pool_block_table = torch.empty(
            (self.max_seqs, pool_table_width), dtype=torch.int32, device=device
        )
        self._decode_block_table = torch.empty(
            (self.max_tokens, pool_table_width),
            dtype=torch.int32,
            device=device,
        )
        self._index_cache = index_cache
        self._parent_table_width = parent_table_width
        self._subpages_per_parent = subpages
        self._parent_stride_pages = parent_stride_pages
        self.block_size = block_size
"""

BIND_NEW = """\
        pool_table_width = parent_table_width * subpages
        device = main_cache.device
        arena = self._selector_arena
        if arena is None:
            arena = _PersistentPooledSelectorArena(
                max_num_seqs=self.max_seqs,
                max_num_batched_tokens=self.max_tokens,
                pool_table_width=pool_table_width,
                device=device,
            )
            self._selector_arena = arena
        else:
            arena.require_fits(
                num_reqs=self.max_seqs,
                num_tokens=self.max_tokens,
                pool_table_width=pool_table_width,
            )
        self._index_cache = index_cache
        self._parent_table_width = parent_table_width
        self._subpages_per_parent = subpages
        self._parent_stride_pages = parent_stride_pages
        self.block_size = block_size
"""

FORWARD_OLD = """\
        update_decode_pools(
            index_cache,
            self._tail,
            state_slots,
            main_metadata.query_start_loc,
            normalized_key,
            gate,
            self.index_kpool_compress_ape,
            main_metadata.slot_mapping[:rows],
            positions,
            num_reqs,
            num_decode_requests=num_decodes,
            max_query_len=int(main_metadata.max_query_len),
            model_block_size=self.block_size,
            parent_stride_pages=self._parent_stride_pages,
        )
        expand_c4_block_table(
            main_metadata.block_table[:num_reqs, : self._parent_table_width],
            self._pool_block_table,
            rows=num_reqs,
            subpages_per_parent=self._subpages_per_parent,
            parent_stride_pages=self._parent_stride_pages,
        )
        seq_lens = self._pool_seq_lens[:live_rows]
        pool_seq_lens(
            positions[:live_rows],
            seq_lens,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            pool_interleave=self.pool_interleave,
        )
        pool_ids = self.pool_topk_indices_buffer[:rows]
        pool_ids.fill_(-1)
        pool_scores = self._pool_scores[:rows] if self.dcp_world_size > 1 else None

        if decode_rows:
            decode_table = self._decode_block_table[:decode_rows]
            gather_c4_block_table_rows(
                self._pool_block_table,
                main_metadata.req_id_per_token[:decode_rows],
                decode_table,
            )
            self.indexer_op.run_paged_topk(
                q=q_fp8[:decode_rows],
                weights=weights[:decode_rows],
                kv_cache=index_cache,
                seq_lens=seq_lens[:decode_rows],
                block_table=decode_table,
                output=pool_ids[:decode_rows],
                scores=(pool_scores[:decode_rows] if pool_scores is not None else None),
                shared_page_table=False,
            )
            if pool_scores is not None:
                _merge_dcp_topk(
                    pool_ids[:decode_rows],
                    pool_scores[:decode_rows],
                    self.dcp_rank,
                    self.dcp_world_size,
                    self.pool_interleave,
                )

        if decode_rows < live_rows:
            query_lens_cpu = main_metadata.prefill_query_lens_cpu
            request_seq_lens_cpu = main_metadata.prefill_seq_lens_cpu
            if query_lens_cpu is None or request_seq_lens_cpu is None:
                raise RuntimeError("GLM selector prefill metadata is incomplete")
            if len(query_lens_cpu) != len(request_seq_lens_cpu):
                raise RuntimeError(
                    "GLM selector prefill request metadata has inconsistent lengths"
                )
            row_start = decode_rows
            for local_request, query_len in enumerate(query_lens_cpu.tolist()):
                row_end = row_start + int(query_len)
                request = num_decodes + local_request
                if self.dcp_world_size > 1:
                    assert pool_scores is not None
                    shared_table = self._pool_block_table[request : request + 1].expand(
                        int(query_len), -1
                    )
                    self.indexer_op.run_paged_topk(
                        q=q_fp8[row_start:row_end],
                        weights=weights[row_start:row_end],
                        kv_cache=index_cache,
                        seq_lens=seq_lens[row_start:row_end],
                        block_table=shared_table,
                        output=pool_ids[row_start:row_end],
                        scores=pool_scores[row_start:row_end],
                        shared_page_table=True,
                    )
                else:
                    total_pool_len = (
                        int(request_seq_lens_cpu[local_request]) // _POOL_SIZE
                    )
                    gather_cu_seq_lens = self._gather_cu_seq_lens[local_request]
                    gather_cu_seq_lens[1].fill_(total_pool_len)
                    self.indexer_op.run_deepgemm_prefill_topk(
                        q=q_fp8[row_start:row_end],
                        weights=weights[row_start:row_end],
                        kv_cache=index_cache,
                        seq_lens=seq_lens[row_start:row_end],
                        block_table=self._pool_block_table[request : request + 1],
                        gather_cu_seq_lens=gather_cu_seq_lens,
                        row_starts=self._pool_seq_starts[row_start:row_end],
                        output=pool_ids[row_start:row_end],
                        total_k_rows=total_pool_len,
                    )
                if pool_scores is not None:
                    _merge_dcp_topk(
                        pool_ids[row_start:row_end],
                        pool_scores[row_start:row_end],
                        self.dcp_rank,
                        self.dcp_world_size,
                        self.pool_interleave,
                    )
                row_start = row_end
            if row_start != live_rows:
                raise RuntimeError(
                    "GLM selector prefill row accounting is inconsistent"
                )
"""

FORWARD_NEW = """\
        arena = self._selector_arena
        if arena is None:
            raise RuntimeError("GLM selector arena is not bound")
        arena.require_fits(
            num_reqs=num_reqs,
            num_tokens=live_rows,
            pool_table_width=self._parent_table_width * self._subpages_per_parent,
        )
        arena.stage_replay_metadata(
            query_start_loc=main_metadata.query_start_loc,
            req_id_per_token=main_metadata.req_id_per_token,
            num_reqs=num_reqs,
            num_decodes=num_decodes,
            live_rows=live_rows,
        )
        update_decode_pools(
            index_cache,
            self._tail,
            state_slots,
            arena.query_start_loc,
            normalized_key,
            gate,
            self.index_kpool_compress_ape,
            main_metadata.slot_mapping[:rows],
            positions,
            num_reqs,
            num_decode_requests=num_decodes,
            max_query_len=int(main_metadata.max_query_len),
            model_block_size=self.block_size,
            parent_stride_pages=self._parent_stride_pages,
        )
        expand_c4_block_table(
            main_metadata.block_table[:num_reqs, : self._parent_table_width],
            arena.request_block_table,
            rows=num_reqs,
            subpages_per_parent=self._subpages_per_parent,
            parent_stride_pages=self._parent_stride_pages,
        )
        seq_lens = arena.pool_seq_lens[:live_rows]
        pool_seq_lens(
            positions[:live_rows],
            seq_lens,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            pool_interleave=self.pool_interleave,
        )
        pool_ids = self.pool_topk_indices_buffer[:rows]
        pool_ids.fill_(-1)
        pool_scores = arena.pool_scores if self.dcp_world_size > 1 else None
        token_block_table = arena.token_block_table[:live_rows]
        gather_c4_block_table_rows(
            arena.request_block_table,
            arena.row_request_ids[:live_rows],
            token_block_table,
        )
        self.indexer_op.run_paged_topk(
            q=q_fp8[:live_rows],
            weights=weights[:live_rows],
            kv_cache=index_cache,
            seq_lens=seq_lens,
            block_table=token_block_table,
            output=pool_ids[:live_rows],
            scores=(pool_scores[:live_rows] if pool_scores is not None else None),
            shared_page_table=False,
        )
        if pool_scores is not None:
            _merge_dcp_topk(
                pool_ids[:live_rows],
                pool_scores[:live_rows],
                self.dcp_rank,
                self.dcp_world_size,
                self.pool_interleave,
            )
"""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} anchor, found {count}")
    return source.replace(old, new, 1)


def transform_source(source: str) -> str:
    source = _replace_once(source, IMPORT_OLD, "", "capture-break import")
    source = _replace_once(
        source,
        CLASS_ANCHOR,
        ARENA_CLASS + "\n\n" + CLASS_ANCHOR,
        "pooled-indexer class",
    )
    source = _replace_once(
        source, INIT_WORKSPACE_OLD, INIT_WORKSPACE_NEW, "workspace initialization"
    )
    source = _replace_once(source, BIND_OLD, BIND_NEW, "cache binding")
    source = _replace_once(
        source,
        "    @eager_break_during_capture\n",
        "",
        "capture-break decorator",
    )
    source = _replace_once(
        source,
        "            query.contiguous().view(-1, _INDEX_HEAD_DIM),\n",
        "            query.view(-1, _INDEX_HEAD_DIM),\n",
        "query workspace",
    )
    return _replace_once(source, FORWARD_OLD, FORWARD_NEW, "selector forward")


def patch_tree(root: Path) -> str:
    target = root / POOLED_INDEXER_RELATIVE
    original = target.read_bytes()
    digest = _digest(original)
    if digest == AFTER_SHA256:
        return digest
    if digest != BEFORE_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected pooled indexer digest {digest}"
        )
    transformed = transform_source(original.decode())
    transformed_bytes = transformed.encode()
    transformed_digest = _digest(transformed_bytes)
    if transformed_digest != AFTER_SHA256:
        raise RuntimeError(
            "patched pooled indexer digest mismatch: "
            f"expected {AFTER_SHA256}, got {transformed_digest}"
        )
    target.write_bytes(transformed_bytes)
    return transformed_digest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(patch_tree(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
