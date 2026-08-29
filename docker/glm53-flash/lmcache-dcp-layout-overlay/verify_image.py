#!/usr/bin/env python3
"""GPU-free verification of the GLM-5.3 LMCache DCP layout contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os

import torch


PHASE_C_IMAGE_ID = (
    "sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b"
)
PURELIB = Path("/opt/glm53-venv/lib/python3.12/site-packages")
MANIFEST = Path("/opt/glm53-runtime/official-lmcache-port-manifest.json")
MANIFEST_SHA256 = "20abaf33308cd1aa5fa39a7087c4bbc9452057e71a281cc21919da88cc86b8c2"
SOURCE_HASHES = {
    "lmcache/integration/vllm/dcp_layout.py": (
        "56999cd19717b88f1287a169d3448bdd46e07767417e55d3a392cb9e5e5d0944"
    ),
    "lmcache/integration/vllm/kv_cache_group_edits.py": (
        "26c03947652b1c85b3303f7dbaad6aa5f1d3ded1fa1988ac237805162c4d6d25"
    ),
    "lmcache/integration/vllm/lmcache_mp_connector.py": (
        "4a9a74a026542fde65d3962cbd7c9f26504d16fb3e0eae9385b8babb2c30384f"
    ),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


@dataclass
class AttentionSpec:
    block_size: int


@dataclass
class FullAttentionSpec(AttentionSpec):
    pass


@dataclass
class MambaSpec:
    block_size: int
    mamba_cache_mode: str = "align"


def geometry_config(
    *,
    interleave: int = 4,
    dcp_size: int = 4,
    max_batched: int = 8192,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(model="org/glm-5.3-flash"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=interleave,
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            world_size=4,
        ),
        cache_config=SimpleNamespace(
            block_size=256,
            mamba_cache_mode="align",
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
    )


def kv_cache_config() -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=FullAttentionSpec(2304)),
            SimpleNamespace(kv_cache_spec=MambaSpec(2304)),
        ]
    )


def verify_exact_imports() -> None:
    require(
        importlib.metadata.version("lmcache") == "0.5.4",
        "Phase C.5 changed the pinned LMCache version",
    )
    modules = {
        relative: importlib.import_module(
            relative.removesuffix(".py").replace("/", ".")
        )
        for relative in SOURCE_HASHES
    }
    for relative, module in modules.items():
        expected = (PURELIB / relative).resolve()
        actual = Path(module.__file__).resolve()
        require(actual == expected, f"wrong runtime import for {relative}: {actual}")
        digest = hashlib.sha256(actual.read_bytes()).hexdigest()
        require(
            digest == SOURCE_HASHES[relative],
            f"runtime source digest changed for {relative}: {digest}",
        )
    require(
        hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == MANIFEST_SHA256,
        "installed source manifest does not describe Phase C.5",
    )
    manifest = json.loads(MANIFEST.read_text())["dcp_interleave_layout"]
    require(
        manifest["sources"] == SOURCE_HASHES,
        "installed source manifest disagrees with runtime source hashes",
    )


def verify_resolved_geometry() -> None:
    from lmcache.integration.vllm.dcp_layout import (
        get_group_tokens_per_block,
        get_lmcache_base_model_name,
        get_lmcache_model_name,
        get_lmcache_scheduler_block_size,
        validate_dcp_support,
        validate_mamba_step_alignment,
    )
    from lmcache.integration.vllm.lmcache_mp_connector import (
        get_lmcache_base_model_name as connector_base_model_name,
        validate_mamba_step_alignment as connector_validate_mamba_step_alignment,
    )

    config = geometry_config()
    kv_config = kv_cache_config()
    spans = get_group_tokens_per_block(config, kv_config)
    require(spans == [9216, 2304], f"wrong GLM-5.3 group spans: {spans}")
    scheduler_block_size = get_lmcache_scheduler_block_size(config, kv_config)
    require(
        scheduler_block_size == 9216,
        f"wrong GLM-5.3 scheduler block: {scheduler_block_size}",
    )

    require(
        connector_validate_mamba_step_alignment is validate_mamba_step_alignment,
        "connector shadows the authoritative DCP geometry validator",
    )
    signature = inspect.signature(connector_validate_mamba_step_alignment)
    require(
        list(signature.parameters) == ["vllm_config", "kv_cache_config"]
        and signature.parameters["kv_cache_config"].default is None,
        f"wrong connector Mamba alignment ABI: {signature}",
    )
    connector_validate_mamba_step_alignment(geometry_config(max_batched=256))
    connector_validate_mamba_step_alignment(config, kv_config)
    try:
        connector_validate_mamba_step_alignment(
            geometry_config(max_batched=2048), kv_config
        )
    except ValueError as exc:
        require("block_size=2304" in str(exc), f"wrong Mamba error: {exc}")
    else:
        raise RuntimeError("Mamba alignment used CLI block 256 instead of 2304")

    validate_dcp_support(config, 1, kv_config)
    for invalid in (0, 1000, 2305):
        try:
            validate_dcp_support(
                geometry_config(interleave=invalid), 1, kv_config
            )
        except ValueError:
            pass
        else:
            raise RuntimeError(f"invalid DCP interleave was accepted: {invalid}")

    decorated = get_lmcache_model_name(config)
    require(
        decorated.endswith("##lmcache-dcp-layout-v1-d4-interleave4"),
        f"cache identity lacks DCP layout namespace: {decorated}",
    )
    require(
        get_lmcache_base_model_name(decorated) == "org/glm-5.3-flash"
        and connector_base_model_name(decorated) == "org/glm-5.3-flash",
        "inverse cache model identity is inconsistent",
    )
    require(
        get_lmcache_model_name(geometry_config(interleave=1))
        == "org/glm-5.3-flash"
        and get_lmcache_model_name(geometry_config(dcp_size=1))
        == "org/glm-5.3-flash",
        "legacy cache identity changed for a trivial topology",
    )


def verify_blocks_first_views() -> None:
    from lmcache.integration.vllm.kv_cache_group_edits import (
        _MambaUnifiedViewEdit,
    )

    pool = torch.arange(3 * 2 * 16, dtype=torch.float32)
    layer = pool.as_strided(
        (3, 1, 1, 13),
        (32, 13, 13, 1),
        storage_offset=16,
    )
    spec = SimpleNamespace(
        block_size=4,
        page_size_bytes=64,
        state_content_size_bytes=52,
    )
    for layout, expected_shape in (
        ("BLHNC", (3, 1, 4, 4)),
        ("BLNHC", (3, 4, 1, 4)),
    ):
        edited = _MambaUnifiedViewEdit().apply(
            spec, layer, {"kv_layout": layout}
        )
        require(
            tuple(edited.shape) == expected_shape,
            f"{layout} produced wrong shape: {tuple(edited.shape)}",
        )
        require(
            edited.stride(0) == 32,
            f"{layout} lost the shared physical pool stride: {edited.stride()}",
        )
        require(
            edited.data_ptr() == layer.data_ptr(),
            f"{layout} unified view is not zero-copy",
        )


def verify_four_rank_ownership() -> None:
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        LMCacheMPSchedulerAdapter,
        ParallelStrategy,
    )

    ranks = [
        ParallelStrategy(
            mla_only=False,
            vllm_world_size=4,
            vllm_worker_id=rank,
            tp_size=4,
            pp_size=1,
            n_servers=1,
        )
        for rank in range(4)
    ]
    require(
        [rank.kv_world_size for rank in ranks] == [4, 4, 4, 4],
        "four-rank hybrid objects no longer require all rank pieces",
    )
    require(
        [rank.kv_worker_id for rank in ranks] == [0, 1, 2, 3],
        "four-rank hybrid shard ownership changed",
    )
    require(
        [rank.kv_tp_size for rank in ranks] == [4, 4, 4, 4],
        "four-rank lookup reader count no longer requires every rank",
    )
    require(
        all(rank.is_kv_writer for rank in ranks),
        "a GLM-5.3 DCP rank stopped writing its opaque shard",
    )
    require(
        "[key, self.tp_size]"
        in inspect.getsource(LMCacheMPSchedulerAdapter.maybe_submit_lookup_request),
        "lookup no longer requires all four rank-owned pieces",
    )


def verify_connector_wiring() -> None:
    from lmcache.integration.vllm import lmcache_mp_connector
    from vllm.v1.attention import backend
    from vllm.v1.attention.backends import gdn_attn

    source = inspect.getsource(lmcache_mp_connector)
    require(
        source.count("vllm_block_size=scheduler_block_size") == 2,
        "scheduler and worker adapters do not share resolved geometry",
    )
    require(
        source.count("model_name=cache_model_name") == 2,
        "scheduler and worker adapters do not share decorated cache identity",
    )
    require(
        "LMCache resolved KV group spans" in source,
        "resolved geometry is not logged",
    )
    require(
        gdn_attn.GDNAttentionMetadataBuilder.get_cudagraph_support(None, None)
        is backend.AttentionCGSupport.UNIFORM_BATCH,
        "Phase C.5 must not enable AttentionCGSupport.ALWAYS",
    )


def verify(*, build_check: bool) -> None:
    del build_check
    require(
        os.environ.get("GLM53_LMCACHE_DCP_BASE_IMAGE_ID") == PHASE_C_IMAGE_ID,
        "Phase C source image provenance is missing",
    )
    verify_exact_imports()
    verify_resolved_geometry()
    verify_blocks_first_views()
    verify_four_rank_ownership()
    verify_connector_wiring()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-check", action="store_true")
    args = parser.parse_args()
    verify(build_check=args.build_check)
    print(
        "PASS GLM Phase C.5: LMCache=0.5.4 spans=9216/2304 "
        "scheduler=9216 interleave=4 namespace=v1 views=BLHNC,BLNHC "
        "ownership=all-four-ranks AttentionCGSupport=UNIFORM_BATCH"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
