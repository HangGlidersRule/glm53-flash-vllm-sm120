#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import os
import subprocess
import sys
from pathlib import Path


VERSIONS = {
    "cupy-cuda13x": "14.0.1",
    "lmcache": "0.5.4",
    "vllm": "0.1.dev0+glm53.fp8perf.479f2ee",
    "b12x": "1.3.0",
    "flashinfer-python": "0.6.18+cu133",
    "nvidia-cutlass-dsl": "4.6.2",
    "opentelemetry-api": "1.44.0",
    "opentelemetry-sdk": "1.44.0",
    "opentelemetry-exporter-prometheus": "0.65b0",
}
CONSOLE_SCRIPTS = {
    "lmcache": "lmcache.cli.main",
    "lmcache_controller": "lmcache.v1.api_server.__main__",
    "lmcache_server": "lmcache.v1.server.__main__",
}
VLLM_EXTENSION_HASHES = {
    "_C_stable_libtorch.abi3.so": (
        "736cddbf12b376e0674d185500b3b2ae01360892170df0372eb3d377edcd2bc0"
    ),
    "_flashkda_C.abi3.so": (
        "0626bda79f6d61d00b7155f4d4a8062f6f0e99c0814d76016c29e6a67a9434a2"
    ),
    "_moe_C_stable_libtorch.abi3.so": (
        "e32d811499361b748b3924c3b86ef178b04cd224c63e3ee4e46b085026e5a145"
    ),
    "_qutlass_C.abi3.so": (
        "36789e4d99ff2b45f5a80b4b4d31c88107d5acd6965da44e66c63fee3ef90b36"
    ),
    "cumem_allocator.abi3.so": (
        "8d48f833d14265027e3942594944c885f788524a7cf374cc9d4c4087f7fbb035"
    ),
    "fs_io_C.abi3.so": (
        "860758910264bd36137cc23fa3e48ed434a4fe78cdda46c32ec706eec1e72718"
    ),
    "spinloop.abi3.so": (
        "755ff7a2c320e676f0a2a7884f1f1d5fbc0939c9bfafd51684e639da6a232674"
    ),
}
LMCACHE_EXTENSION_HASHES = {
    "cuda_ops.cpython-312-x86_64-linux-gnu.so": (
        "bf3bc464f058797d9930f1cc152eeb351081c098d0a1b8964eaa183085e9f844"
    ),
    "lmcache_fs.cpython-312-x86_64-linux-gnu.so": (
        "83970d97e80f035311ec62026052271839202bf8c5791fd3e2205de9b442d26d"
    ),
    "lmcache_native.cpython-312-x86_64-linux-gnu.so": (
        "7f1d660b6c36555b94dcc132c8102d676ff91e9680029c00900512bb207e440d"
    ),
    "lmcache_redis.cpython-312-x86_64-linux-gnu.so": (
        "55b8e35453b57ffb4c8ac4d415c81b316e052cdfe50b5052bba3a2c579f73c92"
    ),
}
VLLM_SOURCE_HASHES = {
    "/opt/glm53-src/vllm/vllm/v1/kv_cache_interface.py": (
        "72acc5ae3f61f7ecbebdb3a3a16b7c69c064d6fd7af23a1fcc3cf946bdaee952"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py": (
        "9f4810a898f2c704382d431f75b67edb3bbb333375c1d3d09c85cbcf2adc1c43"
    ),
}
CUPY_DIST_INFO = "cupy_cuda13x-14.0.1.dist-info"
CUPY_RECORD_SHA256 = (
    "6355efcea20303e5f73bb42c88e7bf9a42071d7210aa3e0cb023611840a240f5"
)
CUPY_RECORD_FILE_COUNT = 2428
LMCACHE_SOURCE_HASHES = {
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/gpu_connector/utils.py": (
        "71f6e2a740a082955a59df3284fa13dc67d123d61268a3a71c986a4488477df4"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/gpu_connector/gpu_connectors.py": (
        "94b230d6ac7cb2fb1676a54a52dfdd322553180729e0eb812d9371d4a494a221"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/platform/torch_ops.py": (
        "5df72787a4ed23e126d260f0ad3fa753599866ef6ae41acf3e9777bcc14f859f"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/admission.py": (
        "40b61e5209de71a8dc0226b7c9d3de00b5870f6042d027c5da35f9f456146d54"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/config.py": (
        "d449bb7e8371d3830b61332de5d2f96bd354f06a4772caeae719f14ef5211a6c"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/l1_manager.py": (
        "63b6f756941f83328322ec04789e404f7c256b89094d8da078e680ab5999f5b1"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/storage_manager.py": (
        "475d0e1607ec503bf29193ec095eb2cfc67e941698ea990cad241a05b369218d"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/storage_controllers/eviction_controller.py": (
        "908a22316ef6e0258a283e629079cb23ea27ab644a313779b867a01b943bdb7d"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/custom_types.py": (
        "a17aca169d443e86231863c88e1092721cc5d3c17b1f0ca04d888aff3af032eb"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/base.py": (
        "98d3e0aedc8dcbb6272ef436d0762a3026c10947c115dd86aeae336535d6829b"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/worker_transfer.py": (
        "dbf81b9a3fa7f9f2ecdc314c4a2e728ab4dbd4a11e4dea7241a37b44fa92ca19"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/async_engine_driven.py": (
        "ad860902b11ed2d2dbfcf3e91e73dead952b9287ed7290a216a60d5a404cad51"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/pickle.py": (
        "56c105a3418e45dd35980e2e737d47b601aa4849cd057dd59676b7d82d5a671a"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/shm.py": (
        "88d82d0ef6b360288bcc560e55d0de6796e2da29863d92cb254572dfb40bdca0"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/modules/engine_driven_transfer.py": (
        "a9a00cfc4a796643f2fe9eb82705b49b57c928a648eb7f02d444651784e34852"
    ),
    "/opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/modules/server_transfer.py": (
        "95fe2ccb4f26370ff31e5d2bb2bb8fe626616fa40c04d142721c5d6ef50d0cf6"
    ),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_prometheus_exporter() -> None:
    from packaging.requirements import Requirement
    from prometheus_client import CollectorRegistry, generate_latest

    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    from opentelemetry.sdk.metrics import MeterProvider

    distribution = importlib.metadata.distribution("opentelemetry-exporter-prometheus")
    for raw in distribution.requires or []:
        requirement = Requirement(raw)
        installed = importlib.metadata.version(requirement.name)
        require(
            requirement.specifier.contains(installed, prereleases=True),
            f"Prometheus exporter needs {raw}, image has {requirement.name} {installed}",
        )

    registry = CollectorRegistry()
    reader = PrometheusMetricReader(registry=registry)
    provider = MeterProvider(metric_readers=[reader])
    provider.get_meter("glm53.verify").create_counter("glm53_verify_total").add(1)
    require(
        b"glm53_verify_total" in generate_latest(registry),
        "PrometheusMetricReader did not export a recorded metric",
    )
    provider.shutdown()

    # The sidecar crashed here: LMCache's Prometheus pull fallback.
    from lmcache.v1.mp_observability.otel_init import init_otel_metrics

    init_otel_metrics(start_http_server=False)


def verify_cupy(*, run_native: bool) -> None:
    """Proves the CuPy that `GPUCacheContext.__init__` imports is the exact
    donor build, and that its one call site works on this GPU.
    """
    import base64

    from packaging.requirements import Requirement

    import cupy

    cupy_root = Path(cupy.__file__).resolve().parent
    site_packages = cupy_root.parent
    require(
        site_packages == Path(sys.prefix) / "lib/python3.12/site-packages",
        f"CuPy is not installed in this venv: {cupy_root}",
    )
    require(cupy.__version__ == "14.0.1", f"wrong CuPy build: {cupy.__version__}")

    dist_info = site_packages / CUPY_DIST_INFO
    record = dist_info / "RECORD"
    require(
        hashlib.sha256(record.read_bytes()).hexdigest() == CUPY_RECORD_SHA256,
        "CuPy RECORD is not the donor wheel's RECORD",
    )
    checked = 0
    for line in record.read_text().splitlines():
        name, digest, size = line.rsplit(",", 2)
        if not digest:
            continue
        payload = (site_packages / name).read_bytes()
        actual = (
            base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
            .rstrip(b"=")
            .decode()
        )
        require(actual == digest.split("=", 1)[1], f"CuPy file changed: {name}")
        require(len(payload) == int(size), f"CuPy file size changed: {name}")
        checked += 1
    require(
        checked == CUPY_RECORD_FILE_COUNT,
        f"CuPy payload has {checked} recorded files, expected {CUPY_RECORD_FILE_COUNT}",
    )

    # CuPy is the only package this lane adds, so every requirement it declares
    # must already be satisfied by the protected base.
    distribution = importlib.metadata.distribution("cupy-cuda13x")
    for raw in distribution.requires or []:
        requirement = Requirement(raw)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        installed = importlib.metadata.version(requirement.name)
        require(
            requirement.specifier.contains(installed, prereleases=True),
            f"CuPy needs {raw}, image has {requirement.name} {installed}",
        )

    # The sidecar crashed here: LMCache's GPU cache context imports CuPy and
    # wraps its own CUDA stream.
    from lmcache.v1.platform.cuda.cache_context import GPUCacheContext

    source = inspect.getsource(GPUCacheContext.__init__)
    for call in ("import cupy", "cupy.cuda.ExternalStream", "launch_host_func"):
        require(call in source, f"GPUCacheContext no longer uses {call}")

    if not run_native:
        return

    import torch

    from lmcache import torch_dev

    device = torch.device("cuda", 0)
    stream = torch_dev.Stream(device=device)
    cupy_stream = cupy.cuda.ExternalStream(stream.cuda_stream, device.index)
    require(
        cupy_stream.ptr == stream.cuda_stream,
        "CuPy ExternalStream did not adopt the LMCache CUDA stream",
    )
    launched: list[str] = []
    cupy_stream.launch_host_func(launched.append, "GPUCacheContext")
    torch.cuda.synchronize()
    require(
        launched == ["GPUCacheContext"],
        f"CuPy host callback did not run on the LMCache stream: {launched}",
    )


def verify_console_scripts() -> None:
    bin_dir = Path(sys.prefix) / "bin"
    for name, module in CONSOLE_SCRIPTS.items():
        script = bin_dir / name
        require(script.is_file(), f"missing console script: {script}")
        require(os.access(script, os.X_OK), f"console script is not executable: {name}")
        shebang = script.read_text().splitlines()[0]
        require(shebang.startswith("#!"), f"{name} has no shebang")
        interpreter = Path(shebang[2:].strip())
        require(
            interpreter.parent == bin_dir and os.access(interpreter, os.X_OK),
            f"console script {name} does not run this venv interpreter: {interpreter}",
        )
        require(
            f"from {module} import main" in script.read_text(),
            f"{name} calls the wrong entry point",
        )
        importlib.import_module(module)


def verify_glm53_mamba_geometry(*, run_native: bool) -> None:
    import torch

    from lmcache.integration.vllm.kv_cache_group_edits import (
        apply_kv_cache_group_edits,
    )
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        KVCacheTensor,
        MLAAttentionSpec,
        MambaSpec,
        create_kv_cache_views,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    num_blocks = 484
    block_size = 2304
    b12x_record_width = 528
    padded_page_size = block_size * b12x_record_width
    # Real GLM-5.3 TP4+MTP3 KDA state dimensions from
    # MambaStateShapeCalculator.kda_state_shape.
    spec = MambaSpec(
        block_size=block_size,
        shapes=((6144, 6), (16, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=padded_page_size,
        mamba_cache_mode="align",
    )
    require(
        spec.real_page_size_bytes == 1_122_304,
        "GLM-5.3 Mamba state geometry changed",
    )
    require(
        num_blocks * spec.real_page_size_bytes == 543_195_136,
        "test no longer reproduces the live failing allocation",
    )

    tensor = KVCacheTensor(
        size=num_blocks * padded_page_size,
        layers=["model.layers.0.linear_attn"],
        layer_stride=num_blocks * padded_page_size,
        block_stride=padded_page_size,
    )
    device = "cuda" if run_native else "meta"
    raw = torch.empty(tensor.size, dtype=torch.int8, device=device)
    unified = create_kv_cache_views(
        raw, spec, num_blocks, KVCacheLayout.LBNHC, tensor
    )[0]
    model_shape = (num_blocks, 1, 1, spec.real_page_size_bytes)
    model_stride = (
        spec.page_size_bytes,
        spec.real_page_size_bytes,
        spec.real_page_size_bytes,
        1,
    )
    require(
        tuple(unified.shape) == model_shape and unified.stride() == model_stride,
        "model-facing Mamba view changed: "
        f"shape={tuple(unified.shape)}, stride={unified.stride()}",
    )
    original = {
        "object": unified,
        "shape": tuple(unified.shape),
        "stride": unified.stride(),
        "storage_offset": unified.storage_offset(),
        "data_ptr": unified.data_ptr(),
    }
    layer_name = "model.layers.0.linear_attn"
    model_caches = {layer_name: unified}
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[tensor],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)
        ],
    )
    connector_caches = apply_kv_cache_group_edits(
        config, model_caches, {"kv_layout": "HND"}
    )
    lmcache_view = connector_caches[layer_name]
    require(
        tuple(lmcache_view.shape)
        == (num_blocks, 1, block_size, b12x_record_width),
        f"LMCache cannot losslessly view unified Mamba pages: {tuple(lmcache_view.shape)}",
    )
    require(
        lmcache_view.stride()
        == (padded_page_size, padded_page_size, b12x_record_width, 1),
        f"LMCache lost the physical Mamba page stride: {lmcache_view.stride()}",
    )
    require(
        lmcache_view.data_ptr() == unified.data_ptr(),
        "LMCache padded Mamba view is not zero-copy",
    )
    require(
        model_caches[layer_name] is original["object"]
        and tuple(unified.shape) == original["shape"]
        and unified.stride() == original["stride"]
        and unified.storage_offset() == original["storage_offset"]
        and unified.data_ptr() == original["data_ptr"],
        "connector mutated the model-facing Mamba view",
    )
    last_content_offset = (
        lmcache_view.storage_offset()
        + (num_blocks - 1) * lmcache_view.stride(0)
        + (block_size - 1) * lmcache_view.stride(2)
        + b12x_record_width
        - 1
    )
    require(
        lmcache_view.storage_offset() >= 0
        and last_content_offset
        < lmcache_view.untyped_storage().nbytes() // lmcache_view.element_size(),
        "LMCache padded Mamba view escaped first/final storage bounds",
    )

    if run_native:
        class _KDABinder:
            def get_state_shape(self):
                return spec.shapes

            def get_state_dtype(self):
                return spec.dtypes

        binder = _KDABinder()
        MambaBase.bind_kv_cache(binder, unified)
        recurrent_state = binder.kv_cache[1]
        require(
            tuple(recurrent_state.shape) == (num_blocks, 16, 128, 128),
            f"KDA recurrent state shape changed: {tuple(recurrent_state.shape)}",
        )
        # Live evidence showed all four ranks registered and captured graphs,
        # while TP3 alone surfaced a prior asynchronous illegal access. Force
        # synchronization after the representative indexed warmup write on
        # every rank so an error is attributed to the rank that launched it.
        for tp_rank in range(4):
            prefill_state_indices = torch.tensor(
                [tp_rank, num_blocks - 1 - tp_rank],
                dtype=torch.long,
                device="cuda",
            )
            last_recurrent_state = torch.full_like(
                recurrent_state[prefill_state_indices], tp_rank
            )
            recurrent_state[prefill_state_indices] = last_recurrent_state
            torch.cuda.synchronize()

    # The port is Mamba-only: B12X sparse MLA retains [B, N, 528] after
    # Attention.bind_kv_cache removes the singleton head dimension.
    b12x_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=b12x_record_width,
        head_size_v=0,
        dtype=torch.uint8,
    )
    b12x_tensor = KVCacheTensor(
        size=2 * b12x_spec.page_size_bytes,
        layers=["model.layers.3.self_attn"],
        layer_stride=2 * b12x_spec.page_size_bytes,
        block_stride=b12x_spec.page_size_bytes,
    )
    b12x_raw = torch.empty(b12x_tensor.size, dtype=torch.int8, device="meta")
    b12x_view = create_kv_cache_views(
        b12x_raw, b12x_spec, 2, KVCacheLayout.LBNHC, b12x_tensor
    )[0]
    require(
        tuple(b12x_view.squeeze(1).shape) == (2, block_size, b12x_record_width),
        f"B12X sparse KV geometry changed: {tuple(b12x_view.shape)}",
    )


def verify_padded_packed_stride(*, run_native: bool) -> None:
    import torch

    from lmcache import device_ops
    from lmcache.lmcache_native import (
        EngineKVFormat,
        PageBufferShapeDesc,
        TransferDirection,
    )
    from lmcache.v1.gpu_connector.utils import (
        make_page_buffer_shape_desc,
        resolve_block_stride_and_log_layout,
    )

    fmt = EngineKVFormat.NL_X_NB_NH_BS_CS
    shape = (484, 1, 2304, 561)
    physical_stride = 15_510_528
    tight_stride = 1_292_544
    padding = 14_217_984
    stride = (physical_stride, tight_stride, 561, 1)
    observed = torch.empty_strided(shape, stride, dtype=torch.int8, device="meta")

    resolved = resolve_block_stride_and_log_layout([observed], fmt, 0, 0)
    require(resolved == physical_stride, "format 12 lost its physical block stride")
    desc = make_page_buffer_shape_desc(
        [observed], fmt, 0, 1, shape[0], shape[2], resolved
    )
    require(
        desc.block_stride_elems == physical_stride,
        "PageBufferShapeDesc does not carry the physical format-12 stride",
    )
    require(
        physical_stride - tight_stride == padding,
        "live GLM-5.3 padding geometry changed",
    )

    def byte_offset(block: int, head: int, token: int, content: int) -> int:
        return (
            block * physical_stride
            + head * shape[2] * shape[3]
            + token * shape[3]
            + content
        )

    require(byte_offset(0, 0, 0, 0) == 0, "block 0 offset is wrong")
    require(
        byte_offset(1, 0, 0, 0) == physical_stride,
        "block 1 used the tight stride",
    )
    require(
        byte_offset(483, 0, 0, 0) == 483 * physical_stride,
        "final block base used the tight stride",
    )
    require(
        byte_offset(483, 0, 2303, 560)
        == 483 * physical_stride + tight_stride - 1,
        "final N/C position escaped the content region",
    )
    require(
        byte_offset(0, 0, 1, 0) - byte_offset(0, 0, 0, 0) == 561,
        "N-axis byte step changed",
    )
    require(
        byte_offset(0, 0, 0, 1) - byte_offset(0, 0, 0, 0) == 1,
        "C-axis byte step changed",
    )
    require(
        shape[2] * shape[3] == tight_stride,
        "H-axis byte step changed",
    )
    require(
        byte_offset(0, 0, 2303, 560) < tight_stride
        and byte_offset(1, 0, 0, 0) >= tight_stride + padding,
        "padding is addressable as format-12 content",
    )

    tight = torch.empty((4, 2, 4, 8), dtype=torch.int8, device="meta")
    require(
        resolve_block_stride_and_log_layout([tight], fmt, 0, 1)
        == tight.stride(0),
        "tight format-12 behavior changed",
    )

    if not run_native:
        return

    nb, nh, bs, cs = 4, 1, 4, 9
    tight_elems = nh * bs * cs
    block_stride = tight_elems + 31
    sentinel = 93

    def padded_buffer() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        backing = torch.full(
            (nb * block_stride,), sentinel, dtype=torch.int8, device="cuda"
        )
        view = torch.as_strided(
            backing,
            (nb, nh, bs, cs),
            (block_stride, bs * cs, cs, 1),
        )
        padding_mask = torch.ones_like(backing, dtype=torch.bool)
        for block in range(nb):
            start = block * block_stride
            padding_mask[start : start + tight_elems] = False
        return backing, view, padding_mask

    source_backing, source, source_padding = padded_buffer()
    token_major = (
        torch.arange(nb * bs * nh * cs, dtype=torch.int16, device="cuda")
        .remainder(101)
        .to(torch.int8)
        .reshape(nb, bs, nh, cs)
    )
    source.copy_(token_major.permute(0, 2, 1, 3))
    expected_object = token_major.reshape(1, nb * bs, nh * cs)
    lmcache_object = torch.zeros_like(expected_object)

    native_desc = PageBufferShapeDesc()
    native_desc.kv_size = 1
    native_desc.nl = 1
    native_desc.nb = nb
    native_desc.bs = bs
    native_desc.nh = nh
    native_desc.hs = cs
    native_desc.element_size = 1
    native_desc.block_stride_elems = block_stride
    ptrs = torch.tensor([source.data_ptr()], dtype=torch.int64, device="cuda")
    block_ids = torch.arange(nb, dtype=torch.int64, device="cuda")

    device_ops.multi_layer_block_kv_transfer(
        ptrs,
        [lmcache_object.data_ptr()],
        block_ids,
        torch.device("cuda"),
        TransferDirection.D2H,
        native_desc,
        nb * bs,
        fmt,
        0,
    )
    torch.cuda.synchronize()
    require(
        torch.equal(lmcache_object, expected_object),
        "native format-12 store used the wrong physical addresses",
    )
    require(
        torch.all(source_backing[source_padding] == sentinel).item(),
        "padding changed during native format-12 store",
    )

    target_backing, target, target_padding = padded_buffer()
    target_ptrs = torch.tensor([target.data_ptr()], dtype=torch.int64, device="cuda")
    device_ops.multi_layer_block_kv_transfer(
        target_ptrs,
        [lmcache_object.data_ptr()],
        block_ids,
        torch.device("cuda"),
        TransferDirection.H2D,
        native_desc,
        nb * bs,
        fmt,
        0,
    )
    torch.cuda.synchronize()
    require(
        torch.equal(target, token_major.permute(0, 2, 1, 3)),
        "native format-12 retrieve used the wrong physical addresses",
    )
    require(
        torch.all(target_backing[target_padding] == sentinel).item(),
        "padding changed during native format-12 retrieve",
    )

    slot_mapping = torch.arange(nb * bs, dtype=torch.int64, device="cuda")
    slot_object = torch.zeros(
        (1, 1, nb * bs, nh * cs), dtype=torch.int8, device="cuda"
    )
    device_ops.multi_layer_kv_transfer(
        slot_object,
        ptrs,
        slot_mapping,
        torch.device("cuda"),
        nb * bs,
        TransferDirection.D2H,
        fmt,
        block_size=bs,
        head_size=cs,
        block_stride_elems=block_stride,
    )
    torch.cuda.synchronize()
    require(
        torch.equal(slot_object[:, 0], expected_object),
        "slot-transfer format-12 store used the wrong physical addresses",
    )
    require(
        torch.all(source_backing[source_padding] == sentinel).item(),
        "padding changed during slot-transfer format-12 store",
    )

    slot_target_backing, slot_target, slot_target_padding = padded_buffer()
    slot_target_ptrs = torch.tensor(
        [slot_target.data_ptr()], dtype=torch.int64, device="cuda"
    )
    device_ops.multi_layer_kv_transfer(
        slot_object,
        slot_target_ptrs,
        slot_mapping,
        torch.device("cuda"),
        nb * bs,
        TransferDirection.H2D,
        fmt,
        block_size=bs,
        head_size=cs,
        block_stride_elems=block_stride,
    )
    torch.cuda.synchronize()
    require(
        torch.equal(slot_target, token_major.permute(0, 2, 1, 3)),
        "slot-transfer format-12 retrieve used the wrong physical addresses",
    )
    require(
        torch.all(slot_target_backing[slot_target_padding] == sentinel).item(),
        "padding changed during slot-transfer format-12 retrieve",
    )


def verify_hybrid_engine_driven_round_trip(*, run_native: bool) -> None:
    """Exercise the four live GLM-5.3 groups through worker gather/scatter."""
    import torch

    from lmcache.lmcache_native import EngineKVFormat
    from lmcache.v1.multiprocess.custom_types import EngineDrivenGroupLayout
    from lmcache.v1.multiprocess.transfer_context.worker_transfer import (
        EngineDrivenTransferContext,
        _EngineDrivenWorkerGroup,
        _validate_group_block_ids,
    )

    layer_counts = (12, 11, 11, 12)
    content_sizes = (561, 561, 561, 528)
    dtypes = (torch.int8, torch.int8, torch.int8, torch.uint8)
    block_size = 2304
    physical_stride = 15_510_528
    require(sum(layer_counts) == 46, "hybrid layer contract changed")
    require(
        all(block_size * size < physical_stride for size in content_sizes),
        "hybrid padding canary geometry is no longer padded",
    )

    layouts: list[EngineDrivenGroupLayout] = []
    layer_offset = 0
    for group_idx, (count, content_size, dtype) in enumerate(
        zip(layer_counts, content_sizes, dtypes, strict=True)
    ):
        layouts.append(
            EngineDrivenGroupLayout(
                object_group_id=group_idx,
                engine_group_idx=group_idx,
                layer_indices=tuple(range(layer_offset, layer_offset + count)),
                tokens_per_block=block_size,
                blocks_per_chunk=1,
                shape=(count, block_size, content_size),
                dtype_str=str(dtype).removeprefix("torch."),
            )
        )
        layer_offset += count

    require(layouts[0].shape == (12, 2304, 561), "group 0 shape changed")
    require(layouts[-1].shape == (12, 2304, 528), "group 3 shape changed")
    uneven_groups = tuple(
        _EngineDrivenWorkerGroup(
            layout=EngineDrivenGroupLayout(
                object_group_id=i,
                engine_group_idx=i,
                layer_indices=(i,),
                tokens_per_block=2304 // blocks_per_chunk,
                blocks_per_chunk=blocks_per_chunk,
                shape=(1, 2304, 8),
                dtype_str="int8",
            ),
            layer_names=(f"layer.{i}",),
            engine_kv_format=None,
        )
        for i, blocks_per_chunk in enumerate((2, 1, 2, 1))
    )
    require(
        _validate_group_block_ids(
            uneven_groups,
            [[0, 1, 2, 3], [4, 5], [6, 7, 8, 9], [10, 11]],
        )
        == 2,
        "unequal group block-ID lengths lost their common token prefix",
    )
    try:
        _validate_group_block_ids(
            uneven_groups,
            [[0, 1, 2, 3], [4], [6, 7, 8, 9], [10, 11]],
        )
    except ValueError:
        pass
    else:
        raise RuntimeError("partial hybrid group coverage did not fail closed")
    if not run_native:
        return

    fmt = EngineKVFormat.NL_X_NB_NH_BS_CS
    block_ids = ([0, 1], [1, 0], [0, 1], [1, 0])
    for tp_rank in range(4):
        device = torch.device("cuda", tp_rank)
        torch.cuda.empty_cache()
        source: dict[str, torch.Tensor] = {}
        source_backings: list[torch.Tensor] = []
        worker_groups: list[_EngineDrivenWorkerGroup] = []
        global_layer = 0
        for group_idx, layout in enumerate(layouts):
            dtype = dtypes[group_idx]
            tight = block_size * content_sizes[group_idx]
            source_backing = torch.full(
                (physical_stride + tight,),
                73,
                dtype=dtype,
                device=device,
            )
            source_backings.append(source_backing)
            source_view = torch.as_strided(
                source_backing,
                (2, 1, block_size, content_sizes[group_idx]),
                (
                    physical_stride,
                    tight,
                    content_sizes[group_idx],
                    1,
                ),
            )
            source_view[0].fill_(group_idx * 7 + 11)
            source_view[1].fill_(group_idx * 7 + 29)
            names: list[str] = []
            for _ in range(layer_counts[group_idx]):
                name = f"model.layers.{global_layer}.kv"
                names.append(name)
                source[name] = source_view
                global_layer += 1
            worker_groups.append(
                _EngineDrivenWorkerGroup(
                    layout=layout,
                    layer_names=tuple(names),
                    engine_kv_format=fmt,
                )
            )

        transfer = EngineDrivenTransferContext()
        transfer._worker_groups = tuple(worker_groups)
        payloads = transfer._gather_group_payloads(
            source, [list(ids) for ids in block_ids]
        )
        torch.cuda.synchronize(device)
        require(
            [len(group) for group in payloads] == [2, 2, 2, 2],
            "hybrid store did not produce every group/chunk",
        )
        for group_idx, group_payloads in enumerate(payloads):
            for chunk_idx, payload in enumerate(group_payloads):
                source_block = block_ids[group_idx][chunk_idx]
                expected = group_idx * 7 + (11 if source_block == 0 else 29)
                require(
                    torch.all(payload == expected).item(),
                    f"TP{tp_rank} group/layer wire order changed",
                )

        # The store payload is now CPU-owned; clear all source GPU pages before
        # allocating the destination, matching a real cache round-trip while
        # staying below the live host's narrow free-memory margin.
        del source, source_backings, source_view, source_backing
        torch.cuda.empty_cache()

        target: dict[str, torch.Tensor] = {}
        target_backings: list[tuple[torch.Tensor, int, int]] = []
        global_layer = 0
        for group_idx in range(4):
            tight = block_size * content_sizes[group_idx]
            target_backing = torch.full(
                (physical_stride + tight,),
                73,
                dtype=dtypes[group_idx],
                device=device,
            )
            target_backings.append((target_backing, tight, group_idx))
            target_view = torch.as_strided(
                target_backing,
                (2, 1, block_size, content_sizes[group_idx]),
                (physical_stride, tight, content_sizes[group_idx], 1),
            )
            target_view.zero_()
            for _ in range(layer_counts[group_idx]):
                target[f"model.layers.{global_layer}.kv"] = target_view
                global_layer += 1

        transfer._scatter_group_payloads(
            target,
            [list(ids) for ids in block_ids],
            payloads,
            skip_first_n_tokens=0,
        )
        torch.cuda.synchronize(device)

        layer_offset = 0
        for group_idx, count in enumerate(layer_counts):
            target_view = target[f"model.layers.{layer_offset}.kv"]
            require(
                torch.all(target_view[0] == group_idx * 7 + 11).item()
                and torch.all(target_view[1] == group_idx * 7 + 29).item(),
                f"TP{tp_rank} hybrid round-trip changed group {group_idx}",
            )
            layer_offset += count
        for backing, tight, group_idx in target_backings:
            require(
                torch.all(backing[tight:physical_stride] == 73).item(),
                f"TP{tp_rank} group {group_idx} padding canary changed",
            )
        require(
            torch.all(target["model.layers.0.kv"][0] == 11).item(),
            "first block boundary failed",
        )
        require(
            torch.all(target["model.layers.45.kv"][1] == 50).item(),
            "final block boundary failed",
        )
        del target, target_backings, target_view, target_backing, payloads
        torch.cuda.empty_cache()


def verify_atomic_hybrid_eviction_backpressure(*, run_native: bool) -> None:
    """Exercise bounded four-rank reserve/evict/retry through real SHM L1."""
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import shared_memory
    import gc
    import threading

    import torch

    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.config import (
        EvictionConfig,
        L1ManagerConfig,
        L1MemoryManagerConfig,
        StorageManagerConfig,
    )
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.storage_manager import StorageManager
    from lmcache.v1 import memory_management
    from lmcache.v1.multiprocess.custom_types import EngineDrivenGroupLayout
    from lmcache.v1.multiprocess.modules.server_transfer import (
        PickleTransferStrategy,
        ShmTransferStrategy,
    )
    from lmcache.v1.multiprocess.transfer_context.base import (
        EngineDrivenContextMetadata,
    )
    from lmcache.v1.multiprocess.transfer_context.shm import ShmSlotDescriptor

    source = inspect.getsource(ShmTransferStrategy.prepare_store)
    require("failure_reason" in source, "SHM admission failure is not structured")
    require(
        "reserve_with_eviction_backpressure"
        in inspect.getsource(
            importlib.import_module(
                "lmcache.v1.multiprocess.modules.server_transfer"
            )
        ),
        "grouped SHM stores do not use bounded eviction backpressure",
    )
    if not run_native:
        return

    pool_size = 2 << 20
    shm_name = f"lmcache_verify_backpressure_{os.getpid()}"
    shm = shared_memory.SharedMemory(
        name=shm_name.lstrip("/"), create=True, size=pool_size
    )
    original_allocate_cpu_memory = memory_management._allocate_cpu_memory
    original_free_cpu_memory = memory_management._free_cpu_memory

    def allocate_test_shm(
        size: int,
        _numa_mapping=None,
        _shm_name=None,
        _use_hugepages: bool = False,
        **_kwargs,
    ) -> torch.Tensor:
        require(size == pool_size, "test SHM allocation size changed")
        return torch.frombuffer(shm.buf, dtype=torch.uint8, count=size)

    def free_test_shm(*_args, **_kwargs) -> None:
        return None

    # The live 48 GiB pool already consumes the host's CUDA pinned-memory
    # budget. Keep services untouched: exercise the real LMCache allocator,
    # L1 manager, eviction controller, and SHM descriptors over a bounded
    # Python-owned SHM mapping while bypassing only cudaHostRegister.
    memory_management._allocate_cpu_memory = allocate_test_shm
    memory_management._free_cpu_memory = free_test_shm
    storage: StorageManager | None = None
    try:
        storage = StorageManager(
            StorageManagerConfig(
                l1_manager_config=L1ManagerConfig(
                    memory_config=L1MemoryManagerConfig(
                        size_in_bytes=pool_size,
                        use_lazy=False,
                        init_size_in_bytes=pool_size,
                        align_bytes=4096,
                        shm_name=shm_name,
                    )
                ),
                eviction_config=EvictionConfig(
                    eviction_policy="LRU",
                    trigger_watermark=0.85,
                    eviction_ratio=0.5,
                ),
                store_admission_timeout_seconds=2.0,
            )
        )
        layer_counts = (12, 11, 11, 12)
        content_sizes = (561, 561, 561, 528)
        dtypes = (torch.int8, torch.int8, torch.int8, torch.uint8)
        block_size = 4
        layouts = tuple(
            EngineDrivenGroupLayout(
                object_group_id=group,
                engine_group_idx=group,
                layer_indices=tuple(range(layers)),
                tokens_per_block=block_size,
                blocks_per_chunk=1,
                shape=(layers, block_size, width),
                dtype_str=str(dtype).removeprefix("torch."),
            )
            for group, (layers, width, dtype) in enumerate(
                zip(layer_counts, content_sizes, dtypes, strict=True)
            )
        )
        metadata = EngineDrivenContextMetadata(
            layout_desc=MemoryLayoutDesc(
                [torch.Size(layouts[0].shape)], [dtypes[0]]
            ),
            block_size=block_size,
            use_mla=True,
            group_layouts=layouts,
        )

        old_keys: list[ObjectKey] = []
        old_index = 0
        while True:
            used, total = storage.get_l1_usage()
            if total and used / total > 0.85:
                break
            key = ObjectKey(
                hashlib.sha256(f"old-{old_index}".encode()).digest(),
                "glm53-backpressure-verify",
                0,
                0,
            )
            detailed = storage.reserve_write_detailed(
                [key], metadata.layout_desc, "new"
            )
            error, memory_obj = detailed[key]
            require(
                error is L1Error.SUCCESS and memory_obj is not None,
                "bounded verifier could not fill L1 above watermark",
            )
            tensor = memory_obj.get_tensor(0)
            require(tensor is not None, "preload object has no tensor")
            tensor.fill_(old_index % 97)
            storage.finish_write([key])
            old_keys.append(key)
            old_index += 1

        used_before, total = storage.get_l1_usage()
        require(
            used_before / total > 0.85,
            "bounded verifier did not cross the eviction watermark",
        )

        pending_writes: dict[tuple[int, str], list[ObjectKey]] = {}
        pending_reads: dict[tuple[int, str], list[ObjectKey]] = {}
        pending_lock = threading.Lock()
        strategy = ShmTransferStrategy(
            storage_manager=storage,
            pending_writes=pending_writes,
            pending_reads=pending_reads,
            pending_lock=pending_lock,
            transfer_key_factory=lambda key, instance_id: (instance_id, key),
            fallback_strategy=PickleTransferStrategy(storage),
        )
        keys_by_transfer: dict[str, list[list[ObjectKey]]] = {}
        for rank in range(4):
            keys_by_transfer[f"rank-{rank}"] = [
                [
                    ObjectKey(
                        hashlib.sha256(
                            f"rank-{rank}-group-{group}".encode()
                        ).digest(),
                        "glm53-backpressure-verify",
                        rank,
                        group,
                    )
                ]
                for group in range(4)
            ]

        barrier = threading.Barrier(4)

        def store_rank(rank: int) -> None:
            transfer_key = f"rank-{rank}"
            barrier.wait()
            response = strategy.prepare_store(
                transfer_key,
                rank,
                metadata,
                lambda key: keys_by_transfer[key],
            )
            require(
                response.context.get("success") is not False,
                f"TP{rank} hybrid store admission failed: {response.context}",
            )
            group_slots = response.context["group_slots"]
            require(
                len(group_slots) == 4 and all(len(slots) == 1 for slots in group_slots),
                f"TP{rank} did not reserve all four groups atomically",
            )
            for group, slots in enumerate(group_slots):
                descriptor = ShmSlotDescriptor.from_dict(slots[0])
                dtype = getattr(torch, descriptor.dtype)
                count = descriptor.length // torch.empty(
                    (), dtype=dtype
                ).element_size()
                slot = torch.frombuffer(
                    shm.buf,
                    dtype=dtype,
                    count=count,
                    offset=descriptor.offset,
                ).view(descriptor.shape)
                canary = torch.full(
                    (slot.numel() + 32,), 93, dtype=dtype
                )
                source_view = canary[16:-16].view(descriptor.shape)
                expected = rank * 17 + group + 1
                source_view.fill_(expected)
                slot.copy_(source_view)
                require(
                    torch.all(canary[:16] == 93).item()
                    and torch.all(canary[-16:] == 93).item(),
                    f"TP{rank} group {group} padding canary changed",
                )
                del slot, source_view, canary
            require(
                strategy.commit_store(
                    transfer_key,
                    rank,
                    b"",
                    metadata,
                    lambda key: keys_by_transfer[key],
                ),
                f"TP{rank} atomic SHM commit failed",
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(store_rank, range(4)))

        stats = storage.get_admission_stats()
        require(stats["waits"] > 0, "capacity pressure did not enter admission wait")
        require(stats["retries"] > 0, "capacity pressure did not retry")
        require(
            stats["successes_after_eviction"] > 0,
            "no hybrid store succeeded after eviction",
        )
        require(
            stats["exhausted_timeouts"] == 0,
            "bounded live-shape verifier exhausted admission deadline",
        )

        new_keys = [
            key
            for rank_groups in keys_by_transfer.values()
            for group in rank_groups
            for key in group
        ]
        require(
            set(storage.get_readable_keys(new_keys)) == set(new_keys),
            "atomic hybrid commit left a partial unreadable group",
        )
        for rank in range(4):
            transfer_key = f"rank-{rank}"
            rank_keys = [
                key for group in keys_by_transfer[transfer_key] for key in group
            ]
            read_results = storage._l1_manager.reserve_read(rank_keys)
            require(
                all(
                    read_results[key][0] is L1Error.SUCCESS
                    and read_results[key][1] is not None
                    for key in rank_keys
                ),
                f"TP{rank} prefetch did not lock every hybrid group",
            )
            response = strategy.prepare_retrieve(
                transfer_key,
                rank,
                lambda key: keys_by_transfer[key],
            )
            require(response.success, f"TP{rank} SHM round-trip missed")
            for group, slots in enumerate(response.context["group_slots"]):
                descriptor = ShmSlotDescriptor.from_dict(slots[0])
                dtype = getattr(torch, descriptor.dtype)
                count = descriptor.length // torch.empty(
                    (), dtype=dtype
                ).element_size()
                slot = torch.frombuffer(
                    shm.buf,
                    dtype=dtype,
                    count=count,
                    offset=descriptor.offset,
                ).view(descriptor.shape)
                require(
                    torch.all(slot == rank * 17 + group + 1).item(),
                    f"TP{rank} group {group} SHM round-trip changed data",
                )
                del slot
            require(
                strategy.commit_retrieve(transfer_key, rank),
                f"TP{rank} retrieve lock release failed",
            )

        old_survivors = storage.get_readable_keys(old_keys)
        status = storage.report_status()["l1_manager"]
        require(
            status["write_locked_count"] == 0
            and status["read_locked_count"] == 0,
            "live-shape verifier leaked L1 locks",
        )
        require(
            not pending_writes
            and not pending_reads
            and status["total_object_count"] == len(old_survivors) + len(new_keys),
            "live-shape verifier leaked partial objects or pending transfers",
        )
    finally:
        try:
            if storage is not None:
                storage.close()
        finally:
            del storage
            memory_management._allocate_cpu_memory = original_allocate_cpu_memory
            memory_management._free_cpu_memory = original_free_cpu_memory
            gc.collect()
            try:
                shm.close()
            finally:
                shm.unlink()


def verify_engine_driven_pickle_group_semantics() -> None:
    """Cover grouped cache hit/miss, partial failure, shapes, and dtypes."""
    import pickle

    import torch

    from lmcache.v1.distributed.api import MemoryLayoutDesc
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.multiprocess.custom_types import EngineDrivenGroupLayout
    from lmcache.v1.multiprocess.modules.server_transfer import PickleTransferStrategy
    from lmcache.v1.multiprocess.transfer_context.base import (
        EngineDrivenContextMetadata,
    )

    class FakeMemoryObj:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._tensor = tensor

        def get_tensor(self, index: int) -> torch.Tensor | None:
            return self._tensor if index == 0 else None

    class FakeRead:
        def __init__(self, values: list[FakeMemoryObj]) -> None:
            self.values = values

        def __enter__(self) -> list[FakeMemoryObj]:
            return self.values

        def __exit__(self, *_args: object) -> None:
            return None

    class FakeStorage:
        def __init__(self) -> None:
            self.objects: dict[str, FakeMemoryObj] = {}
            self.fail_key: str | None = None
            self.aborted: list[str] = []

        def reserve_write(
            self, keys: list[str], layout: MemoryLayoutDesc, _mode: str
        ) -> dict[str, FakeMemoryObj]:
            return {
                key: FakeMemoryObj(torch.empty(layout.shapes[0], dtype=layout.dtypes[0]))
                for key in keys
                if key not in self.objects and key != self.fail_key
            }

        def reserve_write_detailed(
            self, keys: list[str], layout: MemoryLayoutDesc, mode: str
        ) -> dict[str, tuple[L1Error, FakeMemoryObj | None]]:
            reserved = self.reserve_write(keys, layout, mode)
            return {
                key: (
                    (L1Error.SUCCESS, reserved[key])
                    if key in reserved
                    else (L1Error.KEY_NOT_WRITABLE, None)
                )
                for key in keys
            }

        def finish_write(self, keys: list[str]) -> None:
            for key in keys:
                self.objects[key] = pending[key]

        def read_prefetched_results(self, keys: list[str]) -> FakeRead:
            return FakeRead([self.objects[key] for key in keys if key in self.objects])

        def finish_read_prefetched(self, _keys: list[str]) -> None:
            return None

        def get_readable_keys(self, keys: list[str]) -> list[str]:
            return [key for key in keys if key in self.objects]

        def abort_write(self, keys: list[str]) -> None:
            self.aborted.extend(keys)
            for key in keys:
                pending.pop(key, None)

        store_admission_timeout_seconds = 0.0

        @staticmethod
        def get_capacity_generation() -> int:
            return 0

        @staticmethod
        def request_immediate_eviction() -> None:
            return None

        @staticmethod
        def wait_for_capacity_change(_generation: int, _timeout: float):
            raise AssertionError("non-capacity fake failures must not wait")

        @staticmethod
        def record_admission_wait() -> None:
            return None

        @staticmethod
        def record_admission_retry() -> None:
            return None

        @staticmethod
        def record_admission_success_after_eviction() -> None:
            return None

        @staticmethod
        def record_admission_timeout() -> None:
            return None

    layouts = (
        EngineDrivenGroupLayout(0, 0, (0,), 2, 1, (1, 2, 3), "int8"),
        EngineDrivenGroupLayout(1, 1, (1,), 2, 1, (1, 2, 2), "uint8"),
    )
    metadata = EngineDrivenContextMetadata(
        layout_desc=MemoryLayoutDesc([torch.Size(layouts[0].shape)], [torch.int8]),
        block_size=2,
        use_mla=True,
        group_layouts=layouts,
    )
    group_keys = [["g0a", "g0b"], ["g1a", "g1b"]]
    payloads = [
        [
            torch.full(layouts[0].shape, 11 + i, dtype=torch.int8)
            for i in range(2)
        ],
        [
            torch.full(layouts[1].shape, 21 + i, dtype=torch.uint8)
            for i in range(2)
        ],
    ]
    storage = FakeStorage()
    strategy = PickleTransferStrategy(storage)
    pending: dict[str, FakeMemoryObj] = {}
    original_reserve = storage.reserve_write

    def reserve_and_track(
        keys: list[str], layout: MemoryLayoutDesc, mode: str
    ) -> dict[str, FakeMemoryObj]:
        reserved = original_reserve(keys, layout, mode)
        pending.update(reserved)
        return reserved

    storage.reserve_write = reserve_and_track  # type: ignore[method-assign]
    resolver = lambda _key: group_keys
    storage.fail_key = "g1b"
    require(
        not strategy.commit_store(
            object(), 1, pickle.dumps(payloads), metadata, resolver
        )
        and set(storage.aborted) == {"g0a", "g0b", "g1a"}
        and not pending,
        "failed grouped reservation was not atomically aborted",
    )
    storage.fail_key = None
    storage.aborted.clear()
    require(
        strategy.commit_store(
            object(), 1, pickle.dumps(payloads), metadata, resolver
        ),
        "hybrid pickle store failed",
    )
    require(
        strategy.commit_store(
            object(), 1, pickle.dumps(payloads), metadata, resolver
        ),
        "all-cached grouped store was not a cache hit",
    )
    retrieved = strategy.prepare_retrieve(object(), 1, resolver)
    require(retrieved.success, "complete grouped retrieve missed")
    round_trip = pickle.loads(retrieved.data)
    require(
        all(
            torch.equal(actual, expected)
            for actual_group, expected_group in zip(
                round_trip, payloads, strict=True
            )
            for actual, expected in zip(
                actual_group, expected_group, strict=True
            )
        ),
        "grouped pickle round-trip changed dtype/shape/content",
    )
    del storage.objects["g1b"]
    require(
        not strategy.prepare_retrieve(object(), 1, resolver).success,
        "partial grouped retrieve did not fail closed",
    )
    require(
        not strategy.commit_store(
            object(), 1, pickle.dumps(payloads[:1]), metadata, resolver
        ),
        "partial grouped store did not fail closed",
    )
    single_metadata = EngineDrivenContextMetadata(
        layout_desc=metadata.layout_desc,
        block_size=2,
        use_mla=True,
        group_layouts=(layouts[0],),
    )
    single_resolver = lambda _key: [["s0a", "s0b"]]
    require(
        strategy.commit_store(
            object(),
            1,
            pickle.dumps(payloads[:1]),
            single_metadata,
            single_resolver,
        )
        and strategy.prepare_retrieve(object(), 1, single_resolver).success,
        "single-group engine-driven behavior regressed",
    )


def verify(*, build_check: bool) -> None:
    for package, expected in VERSIONS.items():
        actual = importlib.metadata.version(package)
        require(actual == expected, f"{package} {actual}, expected {expected}")

    verify_prometheus_exporter()
    verify_cupy(run_native=not build_check)
    verify_console_scripts()
    verify_glm53_mamba_geometry(run_native=not build_check)
    verify_padded_packed_stride(run_native=not build_check)
    verify_engine_driven_pickle_group_semantics()
    verify_hybrid_engine_driven_round_trip(run_native=not build_check)
    verify_atomic_hybrid_eviction_backpressure(run_native=not build_check)

    import torch
    import vllm
    from lmcache.integration.vllm import lmcache_mp_connector
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
    from vllm.v1.attention.backends.mla import indexer as b12x_indexer
    from vllm.v1.attention.backends.utils import get_kv_cache_layout
    from vllm.v1.kv_cache_interface import KVCacheLayout, MambaSpec

    require(issubclass(LMCacheMPConnector, SupportsHMA), "LMCache HMA is unavailable")
    require(
        lmcache_mp_connector.LMCacheMPConnector is LMCacheMPConnector,
        "LMCache multiprocess connector export is inconsistent",
    )
    require(b12x_indexer.KVCacheLayout is KVCacheLayout, "B12X layout API changed")
    require(callable(get_kv_cache_layout), "get_kv_cache_layout is unavailable")
    mamba_spec = MambaSpec(
        block_size=8,
        shapes=((2, 3), (4,)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=32,
        num_prefill_checkpoint_blocks=1,
        num_heads=2,
        tokens_per_state=8,
    )
    require(
        isinstance(inspect.getattr_static(MambaSpec, "real_page_size_bytes"), property),
        "official MambaSpec unified geometry is unavailable",
    )
    require(mamba_spec.real_page_size_bytes == 28, "wrong unified Mamba state size")
    require(mamba_spec.page_size_bytes == 32, "wrong padded unified Mamba page size")

    for source, expected in VLLM_SOURCE_HASHES.items():
        actual = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        require(actual == expected, f"vLLM source hash changed: {source}")
    for source, expected in LMCACHE_SOURCE_HASHES.items():
        actual = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        require(actual == expected, f"LMCache source hash changed: {source}")

    root = Path(vllm.__file__).resolve().parent
    for name, expected in VLLM_EXTENSION_HASHES.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        require(actual == expected, f"protected vLLM extension changed: {name}")

    lmcache_root = Path(importlib.import_module("lmcache").__file__).resolve().parent
    for name, expected in LMCACHE_EXTENSION_HASHES.items():
        module_name = f"lmcache.{name.split('.', 1)[0]}"
        importlib.import_module(module_name)
        actual = hashlib.sha256((lmcache_root / name).read_bytes()).hexdigest()
        require(actual == expected, f"LMCache extension changed: {name}")

    require(torch.version.cuda == "13.3", f"protected CUDA ABI changed: {torch.version.cuda}")
    if not build_check:
        for cli in (["vllm", "--help"], ["lmcache", "--help"]):
            result = subprocess.run(
                cli,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            require(result.returncode == 0, f"{cli[0]} CLI failed: {result.stderr}")

        # lmcache_server takes positional arguments and has no --help; reaching
        # its usage message proves the console script dispatches to the entry point.
        usage = subprocess.run(
            ["lmcache_server"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        require(
            "lmcache_server <host> <port> <storage>" in usage.stdout,
            f"lmcache_server console script did not reach its entry point: {usage.stdout}",
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-check", action="store_true")
    parser.add_argument("--backpressure-only", action="store_true")
    args = parser.parse_args()
    if args.backpressure_only:
        verify_atomic_hybrid_eviction_backpressure(run_native=True)
        print(
            "PASS atomic-hybrid-shm-backpressure ranks=4 groups=4 "
            "eviction=immediate retry=bounded round-trip=exact locks=clean"
        )
        return 0
    verify(build_check=args.build_check)
    print(
        "PASS LMCache=0.5.4 HMA=on layout=official MambaSpec=unified B12X=preserved "
        "format12=padded-physical-stride otel-prometheus=0.65b0 "
        "cupy-cuda13x=14.0.1 "
        "console-scripts=lmcache,lmcache_controller,lmcache_server"
    )
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"FAIL: {exc}", file=sys.stderr)
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
