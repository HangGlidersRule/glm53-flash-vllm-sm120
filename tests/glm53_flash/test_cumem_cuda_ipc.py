from __future__ import annotations

import ctypes
import importlib.util
import os
import stat
import tempfile
import threading
import time
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/official-lmcache-port"
CUDA_PLATFORM = LANE / "payload/site-packages/lmcache/v1/platform/cuda"
CUMEM_IPC = CUDA_PLATFORM / "cumem_ipc.py"
IPC_WRAPPER = CUDA_PLATFORM / "ipc_wrapper.py"
CACHE_CONTEXT = CUDA_PLATFORM / "cache_context.py"
WORKER_TRANSFER = (
    LANE
    / "payload/site-packages/lmcache/v1/multiprocess/transfer_context/worker_transfer.py"
)
ADAPTER = (
    LANE
    / "payload/site-packages/lmcache/integration/vllm/vllm_multi_process_adapter.py"
)
DOCKERFILE = LANE / "Dockerfile.cumem-ipc"
BUILD = LANE / "build_cumem_ipc.sh"
VERIFIER = LANE / "verify_cumem_ipc.py"


def _load_cumem_ipc():
    spec = importlib.util.spec_from_file_location("cumem_ipc_under_test", CUMEM_IPC)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeImporter:
    def __init__(self) -> None:
        self.imported: list[object] = []
        self.closed: list[object] = []

    def import_allocation(self, descriptor):
        mapping = object()
        self.imported.append((descriptor, mapping))
        return mapping

    def close_allocation(self, mapping) -> None:
        self.closed.append(mapping)


def _descriptor(module, *, allocation_id: str = "allocation-0", size: int = 4096):
    return module.CuMemAllocationDescriptor(
        protocol_version=1,
        allocation_id=allocation_id,
        device_uuid="GPU-test",
        allocation_size=size,
        broker_path="/tmp/test.sock",
        broker_token="token",
        handle_type="posix_fd",
    )


def test_red_vllm_heap_handle_is_dereferenced_before_cuda_export():
    module = _load_cumem_ipc()
    held = ctypes.c_uint64(0x12345678)

    assert module.generic_handle_from_holder(ctypes.addressof(held)) == held.value
    with pytest.raises(module.CuMemIPCUnsupportedError, match="chunked"):
        module.generic_handle_from_holder([ctypes.addressof(held)])


def test_red_cumem_registry_deduplicates_aliases_and_refcounts():
    module = _load_cumem_ipc()
    importer = FakeImporter()
    registry = module.ImportedCuMemRegistry(importer)
    descriptor = _descriptor(module)

    first = registry.acquire(descriptor)
    second = registry.acquire(descriptor)
    assert first is second
    assert len(importer.imported) == 1
    assert registry.refcount(descriptor) == 2

    registry.release(descriptor)
    assert not importer.closed
    registry.release(descriptor)
    assert importer.closed == [first]


def test_red_cumem_registry_rejects_incompatible_duplicate_descriptor():
    module = _load_cumem_ipc()
    registry = module.ImportedCuMemRegistry(FakeImporter())
    registry.acquire(_descriptor(module))
    with pytest.raises(ValueError, match="incompatible"):
        registry.acquire(_descriptor(module, size=8192))


@pytest.mark.parametrize(
    ("shape", "stride", "offset", "storage_nbytes", "itemsize"),
    [
        ((4, 1, 8, 7), (64, 64, 8, 1), 0, 256, 1),
        ((4, 1, 8, 4), (64, 64, 8, 1), 3, 256, 1),
        ((2, 3), (6, 2), 16, 64, 2),
    ],
)
def test_red_padded_views_validate_physical_extent(
    shape, stride, offset, storage_nbytes, itemsize
):
    module = _load_cumem_ipc()
    module.validate_tensor_view(
        allocation_size=4096,
        storage_offset_bytes=offset,
        storage_nbytes=storage_nbytes,
        shape=shape,
        stride=stride,
        itemsize=itemsize,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"shape": (2, 2), "stride": (1,), "itemsize": 1}, "rank"),
        ({"shape": (2,), "stride": (-1,), "itemsize": 1}, "negative"),
        (
            {
                "shape": (8,),
                "stride": (1,),
                "storage_offset_bytes": 60,
                "storage_nbytes": 64,
                "allocation_size": 64,
                "itemsize": 1,
            },
            "allocation",
        ),
        (
            {
                "shape": (8,),
                "stride": (2,),
                "storage_offset_bytes": 0,
                "storage_nbytes": 8,
                "allocation_size": 64,
                "itemsize": 1,
            },
            "storage",
        ),
    ],
)
def test_red_malformed_tensor_views_fail_closed(kwargs, message):
    module = _load_cumem_ipc()
    defaults = {
        "allocation_size": 64,
        "storage_offset_bytes": 0,
        "storage_nbytes": 64,
        "shape": (2,),
        "stride": (1,),
        "itemsize": 1,
    }
    defaults.update(kwargs)
    with pytest.raises(ValueError, match=message):
        module.validate_tensor_view(**defaults)


def test_red_fd_broker_transfers_duplicate_fd_and_releases_once(tmp_path):
    module = _load_cumem_ipc()
    broker = module.CuMemFDBroker(tmp_path)
    original, temp_name = tempfile.mkstemp(dir=tmp_path)
    os.unlink(temp_name)
    os.write(original, b"canary")
    try:
        lease = broker.register(("GPU-test", 1, 4096), original)
        assert Path(lease.broker_path).name.startswith(f"lmcu-{os.getpid()}-")
        duplicate = module.receive_fd(
            lease.broker_path,
            lease.broker_token,
            lease.allocation_id,
            broker_root=tmp_path,
        )
        try:
            os.lseek(duplicate, 0, os.SEEK_SET)
            assert os.read(duplicate, 6) == b"canary"
        finally:
            os.close(duplicate)
        lease.close()
        lease.close()
        assert broker.registration_count == 0
    finally:
        broker.close()
        os.close(original)


def test_red_get_fd_broker_requires_explicit_existing_shared_root(
    tmp_path, monkeypatch
):
    module = _load_cumem_ipc()
    monkeypatch.delenv("LMCACHE_CUMEM_BROKER_DIR", raising=False)
    with pytest.raises(
        module.CuMemIPCUnsupportedError,
        match=r"LMCACHE_CUMEM_BROKER_DIR.*mount namespace",
    ):
        module.get_fd_broker()

    missing = tmp_path / "missing"
    monkeypatch.setenv("LMCACHE_CUMEM_BROKER_DIR", str(missing))
    with pytest.raises(module.CuMemIPCUnsupportedError, match="does not exist"):
        module.get_fd_broker()

    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    monkeypatch.setenv("LMCACHE_CUMEM_BROKER_DIR", str(shared))
    broker = module.get_fd_broker()
    try:
        assert Path(broker.path).parent == shared
        assert stat.S_IMODE(os.lstat(broker.path).st_mode) == 0o600
    finally:
        broker.close()


def test_red_broker_root_rejects_symlink_non_directory_and_foreign_owner(
    tmp_path, monkeypatch
):
    module = _load_cumem_ipc()
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(module.CuMemIPCUnsupportedError, match="symlink"):
        module.CuMemFDBroker(alias)

    regular = tmp_path / "regular"
    regular.write_text("not a directory")
    with pytest.raises(module.CuMemIPCUnsupportedError, match="directory"):
        module.CuMemFDBroker(regular)

    real_uid = os.getuid()
    monkeypatch.setattr(module.os, "getuid", lambda: real_uid + 1)
    with pytest.raises(module.CuMemIPCUnsupportedError, match="owned"):
        module.CuMemFDBroker(real)


def test_red_importer_rejects_traversal_symlink_foreign_and_bad_mode_paths(
    tmp_path, monkeypatch
):
    module = _load_cumem_ipc()
    shared = tmp_path / "shared"
    shared.mkdir()
    broker = module.CuMemFDBroker(shared)
    original, temp_name = tempfile.mkstemp(dir=shared)
    os.unlink(temp_name)
    try:
        lease = broker.register("allocation", original)
        outside = tmp_path / "outside.sock"
        with pytest.raises(module.CuMemIPCUnsupportedError, match="under configured"):
            module.receive_fd(
                str(shared / ".." / outside.name),
                lease.broker_token,
                lease.allocation_id,
                broker_root=shared,
                retry_timeout=0,
            )

        alias = shared / "alias.sock"
        alias.symlink_to(lease.broker_path)
        with pytest.raises(module.CuMemIPCUnsupportedError, match="symlink"):
            module.receive_fd(
                str(alias),
                lease.broker_token,
                lease.allocation_id,
                broker_root=shared,
                retry_timeout=0,
            )

        os.chmod(lease.broker_path, 0o660)
        with pytest.raises(module.CuMemIPCUnsupportedError, match="0600"):
            module.receive_fd(
                lease.broker_path,
                lease.broker_token,
                lease.allocation_id,
                broker_root=shared,
                retry_timeout=0,
            )
        os.chmod(lease.broker_path, 0o600)

        real_lstat = module.os.lstat

        def foreign_lstat(path):
            result = real_lstat(path)
            if os.fspath(path) == lease.broker_path:
                values = list(result)
                values[4] = os.getuid() + 1
                return os.stat_result(values)
            return result

        monkeypatch.setattr(module.os, "lstat", foreign_lstat)
        with pytest.raises(module.CuMemIPCUnsupportedError, match="owned"):
            module.receive_fd(
                lease.broker_path,
                lease.broker_token,
                lease.allocation_id,
                broker_root=shared,
                retry_timeout=0,
            )
    finally:
        broker.close()
        os.close(original)


def test_red_token_rejection_and_server_retry_are_fail_closed(tmp_path):
    module = _load_cumem_ipc()
    broker = module.CuMemFDBroker(tmp_path)
    original, temp_name = tempfile.mkstemp(dir=tmp_path)
    os.unlink(temp_name)
    try:
        lease = broker.register("allocation", original)
        with pytest.raises(module.CuMemIPCUnsupportedError, match="rejected"):
            module.receive_fd(
                lease.broker_path,
                "wrong-token",
                lease.allocation_id,
                broker_root=tmp_path,
                retry_timeout=0,
            )

        hidden = tmp_path / "temporarily-hidden.sock"
        os.rename(lease.broker_path, hidden)
        result: list[int | BaseException] = []

        def receive() -> None:
            try:
                result.append(
                    module.receive_fd(
                        lease.broker_path,
                        lease.broker_token,
                        lease.allocation_id,
                        broker_root=tmp_path,
                        retry_timeout=1,
                    )
                )
            except BaseException as exc:
                result.append(exc)

        thread = threading.Thread(target=receive)
        thread.start()
        time.sleep(0.1)
        os.rename(hidden, lease.broker_path)
        thread.join(timeout=2)
        assert len(result) == 1 and isinstance(result[0], int)
        os.close(result[0])
    finally:
        broker.close()
        os.close(original)


def test_red_stale_socket_from_exporter_crash_is_cleaned(tmp_path):
    module = _load_cumem_ipc()
    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read_fd)
        broker = module.CuMemFDBroker(tmp_path)
        os.write(write_fd, broker.path.encode())
        os.close(write_fd)
        os._exit(0)
    os.close(write_fd)
    stale = Path(os.read(read_fd, 4096).decode())
    os.close(read_fd)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert stale.exists()

    broker = module.CuMemFDBroker(tmp_path)
    try:
        assert not stale.exists()
    finally:
        broker.close()


def test_red_private_tmp_diagnostic_names_mount_namespace_and_shared_root(tmp_path):
    module = _load_cumem_ipc()
    shared = tmp_path / "shared"
    shared.mkdir()
    private_exporter_tmp = tmp_path / "p"
    private_exporter_tmp.mkdir()
    private_broker = module.CuMemFDBroker(private_exporter_tmp)
    try:
        with pytest.raises(
            module.CuMemIPCUnsupportedError,
            match=r"mount namespace.*LMCACHE_CUMEM_BROKER_DIR",
        ):
            module.receive_fd(
                private_broker.path,
                "token",
                "allocation",
                broker_root=shared,
                retry_timeout=0,
            )
    finally:
        private_broker.close()


def test_red_wrapper_selects_cumem_without_changing_ordinary_or_raw_wrappers():
    source = IPC_WRAPPER.read_text()
    assert "class CudaIPCWrapper" in source
    assert "class RawCudaIPCWrapper" in source
    assert "class CuMemCudaIPCWrapper" in source
    assert "find_cumem_allocation" in source
    assert "storage._share_cuda_()" in source
    assert "cudaIpcGetMemHandle" in source


def test_red_both_peers_retain_wrappers_and_close_mappings_and_leases():
    server = CACHE_CONTEXT.read_text()
    worker = WORKER_TRANSFER.read_text()
    assert "self._ipc_wrappers" in server
    assert "ipc_wrapper.close()" in server
    assert "self._ipc_wrappers" in worker
    assert "for wrapper in self._ipc_wrappers" in worker
    assert "close()" in worker
    # Unregister must drop every tensor alias before releasing imported mappings,
    # continue best-effort closes after a failure, and never swallow the error.
    assert "close_errors" in server or "ExceptionGroup" in server or "BaseException" in server
    assert "kv_caches_.clear()" in server


def test_red_four_hybrid_aliases_unregister_releases_imported_registry_exactly_once():
    """Register four hybrid-group aliases, unregister, assert no imported leak."""
    module = _load_cumem_ipc()
    importer = FakeImporter()
    registry = module.ImportedCuMemRegistry(importer)
    descriptor = _descriptor(module, allocation_id="hybrid-rank0")

    aliases = [registry.acquire(descriptor) for _ in range(4)]
    assert len(set(id(a) for a in aliases)) == 1
    assert registry.registration_count == 1
    assert registry.alias_refcount_total == 4
    assert registry.refcount(descriptor) == 4

    # Simulate context unregister: release every alias view exactly once.
    for _ in range(4):
        registry.release(descriptor)

    assert registry.registration_count == 0
    assert registry.alias_refcount_total == 0
    assert registry.refcount(descriptor) == 0
    assert importer.closed == [aliases[0]]


def test_red_close_failure_keeps_imported_entry_visible_and_continues_siblings():
    module = _load_cumem_ipc()

    class FlakyImporter(FakeImporter):
        def __init__(self) -> None:
            super().__init__()
            self.fail_on = set()

        def close_allocation(self, mapping) -> None:
            if id(mapping) in self.fail_on:
                self.fail_on.discard(id(mapping))
                raise RuntimeError("simulated cuMemRelease failure")
            super().close_allocation(mapping)

    importer = FlakyImporter()
    registry = module.ImportedCuMemRegistry(importer)
    keep = _descriptor(module, allocation_id="keep-alive")
    boom = _descriptor(module, allocation_id="boom", size=8192)
    mapping_keep = registry.acquire(keep)
    mapping_boom = registry.acquire(boom)
    importer.fail_on.add(id(mapping_boom))

    with pytest.raises(RuntimeError, match="simulated cuMemRelease failure"):
        registry.release(boom)

    # Failed close must remain visible — never pop-then-drop the mapping.
    assert registry.registration_count == 2
    assert registry.refcount(boom) == 1
    assert mapping_boom not in importer.closed

    registry.release(keep)
    assert importer.closed == [mapping_keep]
    assert registry.registration_count == 1

    registry.release(boom)
    assert mapping_boom in importer.closed
    assert registry.registration_count == 0
    assert registry.alias_refcount_total == 0


def test_red_status_and_helpers_expose_imported_allocation_and_alias_refcounts():
    module = _load_cumem_ipc()
    assert hasattr(module, "imported_alias_refcount_total")
    assert "imported_cumem_allocation_count" in (
        LANE
        / "payload/site-packages/lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py"
    ).read_text()
    assert "imported_cumem_alias_refcount" in (
        LANE
        / "payload/site-packages/lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py"
    ).read_text()
    source = CUMEM_IPC.read_text()
    assert "alias_refcount_total" in source


def test_red_unregister_preserves_contexts_and_allows_four_gpu_reregistration():
    module = _load_cumem_ipc()

    class Mapping:
        def __init__(self, device_index: int) -> None:
            self.device_index = device_index

    class FourGPUImporter(FakeImporter):
        def import_allocation(self, descriptor):
            mapping = Mapping(int(descriptor.device_uuid.removeprefix("GPU-")))
            self.imported.append((descriptor, mapping))
            return mapping

    importer = FourGPUImporter()
    registry = module.ImportedCuMemRegistry(importer)
    descriptors = [
        _descriptor(module, allocation_id=f"round-trip-{rank}")._replace(
            device_uuid=f"GPU-{rank}"
        )
        for rank in range(4)
    ]

    for _registration_round in range(2):
        for descriptor in descriptors:
            aliases = [registry.acquire(descriptor) for _ in range(4)]
            assert len({id(alias) for alias in aliases}) == 1
        assert registry.registration_count == 4
        assert registry.alias_refcount_total == 16

        for descriptor in descriptors:
            for _alias in range(4):
                registry.release(descriptor)
        assert registry.registration_count == 0
        assert registry.alias_refcount_total == 0

    assert len(importer.imported) == 8
    assert len(importer.closed) == 8


def test_red_production_payload_never_resets_or_destroys_cuda_contexts():
    forbidden = (
        "cudaDeviceReset",
        "cuDevicePrimaryCtxReset",
        "cuDevicePrimaryCtxRelease",
        "cuCtxDestroy",
    )
    payload = LANE / "payload"
    for source_path in payload.rglob("*"):
        if source_path.is_file():
            source = source_path.read_text(errors="ignore")
            for symbol in forbidden:
                assert symbol not in source, f"{symbol} found in {source_path}"


def test_red_cache_context_close_drops_aliases_even_when_one_wrapper_fails():
    source = CACHE_CONTEXT.read_text()
    assert "_tensor = None" in source or "getattr(ipc_wrapper, \"_tensor\"" in source
    assert "close_errors" in source
    driven = (
        LANE
        / "payload/site-packages/lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py"
    ).read_text()
    assert "imported_registration_count" in driven
    assert "imported_cumem_allocation_count" in driven


def test_red_auto_falls_back_only_before_registration_and_forced_mode_fails():
    source = ADAPTER.read_text()
    assert "CuMemIPCUnsupportedError" in source
    assert "falling back to engine-driven " in source
    assert '"before registration"' in source
    assert "MPTransferMode.LMCACHE_DRIVEN" in source


def test_red_heartbeat_is_five_seconds_and_runtime_reports_cumem_mode():
    adapter = ADAPTER.read_text()
    worker = WORKER_TRANSFER.read_text()
    assert "heartbeat_interval = 5.0" in adapter
    assert "cumem_cuda_ipc" in worker


def test_red_thin_image_and_native_four_gpu_proof_are_wired():
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text()
    verifier = VERIFIER.read_text()
    assert (
        "sha256:7d5efdc4af6ceaa61deeaa529963718da099837ca4e04742fb09f5fe78129251"
        in dockerfile
    )
    assert "pip install" not in dockerfile
    assert "nvcc" not in dockerfile
    assert "RUN --mount=type=bind,source=.,target=/tmp/cumem-ipc,ro" in dockerfile
    assert "docker push" not in build
    assert "DOCKER_BUILDKIT=1 docker build" in build
    assert "--gpus all" in build
    assert build.count("--cross-container-broker-") == 2
    assert build.count("LMCACHE_CUMEM_BROKER_DIR=/run/lmcache-cumem") >= 3
    assert '--volume "${BROKER_VOLUME}:/run/lmcache-cumem"' in build
    for contract in (
        "for device_index in range(4)",
        "CuMemAllocator",
        "padding canary",
        "bidirectional",
        "nvidia-smi",
        "server_pid",
        "registration_count",
        "private_tmp_rejected",
        "shared_broker",
        "re-register",
        "context-only",
        "imported memory released",
        "server remains",
        "alias_refcount",
    ):
        assert contract in verifier
