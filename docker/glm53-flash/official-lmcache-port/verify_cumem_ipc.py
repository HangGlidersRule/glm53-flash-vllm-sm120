#!/opt/glm53-venv/bin/python
"""Build checks and bounded native four-GPU cuMem CUDA IPC proof."""

from __future__ import annotations

from pathlib import Path
import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import tempfile
import time


SITE = Path("/opt/glm53-venv/lib/python3.12/site-packages")
MANIFEST = Path("/opt/glm53-runtime/official-lmcache-port-manifest.json")
INTERPOSER = Path("/opt/glm53-runtime/libcumem-shareable.so")
ALLOC_BYTES = 2 << 20
ALLOC_MIB = ALLOC_BYTES // (1 << 20)
PADDING_CANARY = 0xA5  # padding canary
WIDTHS = (7, 7, 7, 4)
PHYSICAL_STRIDE = 128
GROUP_OFFSETS = (0, 4096, 8192, 12288)
BROKER_PROOF_DESCRIPTOR = "cross-container-descriptor.json"
BROKER_PROOF_RESULT = "cross-container-result.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_check() -> None:
    manifest = json.loads(MANIFEST.read_text())
    parity = manifest["cumem_cuda_ipc"]
    if parity["base_image_id"] != (
        "sha256:7d5efdc4af6ceaa61deeaa529963718da099837ca4e04742fb09f5fe78129251"
    ):
        raise RuntimeError("cuMem parity base image is not pinned")
    if parity["broker_directory_env"] != "LMCACHE_CUMEM_BROKER_DIR":
        raise RuntimeError("cuMem shared broker directory env is not pinned")
    if parity["broker_root_contract"] != (
        "pre-existing writable same-UID non-symlink directory mounted at the "
        "same absolute path in exporter and importer"
    ):
        raise RuntimeError("cuMem shared broker root contract is not pinned")
    if parity["verifier_sha256"] != sha256(Path(__file__)):
        raise RuntimeError("cuMem native verifier hash mismatch")
    for relative, digest in parity["sources"].items():
        path = (
            Path("/opt/glm53-runtime/cumem_shareable_interposer.c")
            if relative == "cumem_shareable_interposer.c"
            else SITE / relative
        )
        if sha256(path) != digest:
            raise RuntimeError(f"cuMem parity payload hash mismatch: {relative}")
    if not INTERPOSER.is_file():
        raise RuntimeError("cuMem shareable-allocation interposer is absent")
    from lmcache.v1.platform.cuda.cumem_ipc import (
        CuMemAllocationDescriptor,
        CuMemFDBroker,
        ImportedCuMemRegistry,
    )
    from lmcache.v1.platform.cuda.ipc_wrapper import (
        CuMemCudaIPCWrapper,
        CudaIPCWrapper,
        RawCudaIPCWrapper,
    )

    assert CuMemAllocationDescriptor and CuMemFDBroker and ImportedCuMemRegistry
    assert CuMemCudaIPCWrapper and CudaIPCWrapper and RawCudaIPCWrapper


def cross_container_broker_exporter() -> None:
    """Publish a normal FD from one container through the shared broker mount."""
    from lmcache.v1.platform.cuda.cumem_ipc import get_fd_broker

    root = Path(os.environ["LMCACHE_CUMEM_BROKER_DIR"])
    fd, path = tempfile.mkstemp(dir=root)
    os.unlink(path)
    os.write(fd, b"cross-container-cumem-broker")
    broker = get_fd_broker()
    lease = broker.register(("cross-container-proof", os.getpid()), fd)
    descriptor = {
        "broker_path": lease.broker_path,
        "broker_token": lease.broker_token,
        "allocation_id": lease.allocation_id,
    }
    temporary = root / f".{BROKER_PROOF_DESCRIPTOR}.{os.getpid()}"
    temporary.write_text(json.dumps(descriptor))
    os.chmod(temporary, 0o600)
    os.replace(temporary, root / BROKER_PROOF_DESCRIPTOR)
    deadline = time.monotonic() + 30
    result_path = root / BROKER_PROOF_RESULT
    try:
        while not result_path.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("cross-container broker importer did not finish")
            time.sleep(0.05)
        result = json.loads(result_path.read_text())
        if result != {"private_tmp_rejected": True, "shared_broker": True}:
            raise RuntimeError(f"cross-container broker proof failed: {result}")
    finally:
        lease.close()
        broker.close()
        os.close(fd)


def cross_container_broker_importer() -> None:
    """Import the FD from a second container with a distinct private /tmp."""
    from lmcache.v1.platform.cuda.cumem_ipc import (
        CuMemIPCUnsupportedError,
        receive_fd,
    )

    root = Path(os.environ["LMCACHE_CUMEM_BROKER_DIR"])
    descriptor_path = root / BROKER_PROOF_DESCRIPTOR
    deadline = time.monotonic() + 30
    while not descriptor_path.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("cross-container broker exporter did not publish")
        time.sleep(0.05)
    descriptor = json.loads(descriptor_path.read_text())

    private_tmp_rejected = False
    try:
        receive_fd(
            "/tmp/exporter-private/lmcu-private.sock",
            descriptor["broker_token"],
            descriptor["allocation_id"],
            retry_timeout=0,
        )
    except CuMemIPCUnsupportedError as exc:
        message = str(exc)
        private_tmp_rejected = (
            "mount namespace" in message and "LMCACHE_CUMEM_BROKER_DIR" in message
        )
    if not private_tmp_rejected:
        raise RuntimeError("private /tmp broker path was not rejected diagnostically")

    fd = receive_fd(
        descriptor["broker_path"],
        descriptor["broker_token"],
        descriptor["allocation_id"],
    )
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.read(fd, 64) != b"cross-container-cumem-broker":
            raise RuntimeError("shared broker transferred the wrong FD")
    finally:
        os.close(fd)
    result_path = root / BROKER_PROOF_RESULT
    result_path.write_text(
        json.dumps({"private_tmp_rejected": True, "shared_broker": True})
    )
    os.chmod(result_path, 0o600)
    print(
        json.dumps(
            {
                "cross_container_broker": "ok",
                "private_tmp_rejected": True,
                "shared_broker": True,
            },
            sort_keys=True,
        )
    )


def _server(command_q, result_q) -> None:
    import cupy
    import torch
    from lmcache.v1.platform.cuda.cumem_ipc import (
        imported_alias_refcount_total,
        imported_registration_count,
    )

    # GPU0 is the server's intentional startup context. Contexts subsequently
    # touched on GPUs 1-3 remain alive and reusable for the daemon lifetime.
    with torch.cuda.device(0):
        torch.empty(1, device="cuda:0")
        with cupy.cuda.Device(0):
            warmup = torch.from_dlpack(cupy.empty(1, dtype=cupy.uint8))
            warmup.fill_(0)
        torch.cuda.synchronize(0)
    del warmup
    gc.collect()
    result_q.put(("server_baseline", os.getpid()))

    # A malformed final alias must close the successful aliases materialized
    # earlier in the same registration attempt without destroying the context.
    kind, encoded = command_q.get(timeout=30)
    if kind != "partial_registration":
        raise RuntimeError("missing partial registration proof")
    partial_wrappers = pickle.loads(encoded)
    partial_tensors = []
    partial_failed = False
    try:
        for wrapper in partial_wrappers:
            partial_tensors.append(wrapper.to_tensor())
    except BaseException:
        partial_failed = True
    finally:
        partial_tensors.clear()
        for wrapper in partial_wrappers:
            wrapper._tensor = None
        gc.collect()
        close_errors = []
        for wrapper in partial_wrappers:
            try:
                wrapper.close()
            except BaseException as exc:
                close_errors.append(exc)
        partial_wrappers.clear()
        gc.collect()
        torch.cuda.empty_cache()
    if close_errors:
        raise ExceptionGroup("partial registration cleanup failed", close_errors)
    if not partial_failed:
        raise RuntimeError("malformed partial registration unexpectedly succeeded")
    if imported_registration_count() or imported_alias_refcount_total():
        raise RuntimeError("partial registration leaked imported aliases")
    result_q.put(("partial_registration_clean", 0, 0))

    for registration_round in range(2):
        wrappers = []
        tensors = []
        for _ in range(4):
            rank, encoded = command_q.get(timeout=30)
            rank_wrappers = pickle.loads(encoded)
            rank_tensors = [wrapper.to_tensor() for wrapper in rank_wrappers]
            for group, tensor in enumerate(rank_tensors):
                expected = (
                    rank * 16 + group
                    if registration_round == 0
                    else 64 + rank * 4 + group
                )
                if not bool((tensor == expected).all().item()):
                    raise RuntimeError(
                        f"round {registration_round} rank {rank} group {group} "
                        "import mismatch"
                    )
            wrappers.extend(rank_wrappers)
            tensors.extend(rank_tensors)
        result_q.put(
            (
                "server_ready" if registration_round == 0 else "server_re_registered",
                os.getpid(),
                imported_registration_count(),
                imported_alias_refcount_total(),
            )
        )

        if command_q.get(timeout=30) != "bidirectional":
            raise RuntimeError("missing bidirectional transfer command")
        # GPU->RAM was verified above. RAM->GPU writes through the same
        # imported mappings, proving bidirectional direct access in each round.
        output_base = 64 if registration_round == 0 else 96
        for index, tensor in enumerate(tensors):
            rank, group = divmod(index, 4)
            tensor.fill_(output_base + rank * 4 + group)
        for device_index in range(4):
            torch.cuda.synchronize(device_index)
        result_q.put(("bidirectional", registration_round))

        expected_close = "close" if registration_round == 0 else "final_close"
        if command_q.get(timeout=30) != expected_close:
            raise RuntimeError(f"missing {expected_close} command")
        tensors.clear()
        gc.collect()
        close_errors = []
        for wrapper in wrappers:
            try:
                wrapper.close()
            except BaseException as exc:
                close_errors.append(exc)
        wrappers.clear()
        gc.collect()
        torch.cuda.empty_cache()
        if close_errors:
            raise ExceptionGroup("native verifier wrapper close failed", close_errors)
        result_q.put(
            (
                "unregistered" if registration_round == 0 else "final_unregistered",
                imported_registration_count(),
                imported_alias_refcount_total(),
            )
        )

    if command_q.get(timeout=30) != "exit":
        raise RuntimeError("missing server exit command")


def _exporter(rank: int, registration_q, command_q, result_q) -> None:
    import torch
    from vllm.device_allocator.cumem import CuMemAllocator
    from lmcache.v1.platform.cuda.ipc_wrapper import CudaIPCWrapper

    torch.cuda.set_device(rank)
    allocator = CuMemAllocator.get_instance()

    def allocate(input_base: int):
        with allocator.use_memory_pool("kv_cache"):
            flat = torch.full(
                (ALLOC_BYTES,),
                PADDING_CANARY,
                dtype=torch.uint8,
                device=f"cuda:{rank}",
            )
        views = []
        for group, (width, offset) in enumerate(
            zip(WIDTHS, GROUP_OFFSETS, strict=True)
        ):
            typed = flat.view(torch.int8) if group < 3 else flat
            view = torch.as_strided(
                typed,
                (4, 1, 8, width),
                (PHYSICAL_STRIDE, PHYSICAL_STRIDE, 16, 1),
                storage_offset=offset,
            )
            view.fill_(input_base + group)
            views.append(view)
        torch.cuda.synchronize(rank)
        wrappers = [CudaIPCWrapper.wrap(view) for view in views]
        return flat, views, wrappers

    def publish(wrappers) -> None:
        registration_q.put(
            (
                rank,
                os.getpid(),
                str(torch.cuda.get_device_properties(rank).uuid),
                pickle.dumps(wrappers),
            )
        )

    def verify(flat, views, output_base: int, registration_round: int) -> None:
        for group, view in enumerate(views):
            expected = output_base + rank * 4 + group
            if not bool((view == expected).all().item()):
                raise RuntimeError(
                    f"round {registration_round} rank {rank} group {group} "
                    "reverse write mismatch"
                )
        host = flat.cpu()
        untouched = host[torch.tensor([not value for value in mask], dtype=torch.bool)]
        if not bool((untouched == PADDING_CANARY).all().item()):
            raise RuntimeError(
                f"round {registration_round} rank {rank} padding canary changed"
            )

    flat, views, wrappers = allocate(rank * 16)
    publish(wrappers)

    mask = bytearray(ALLOC_BYTES)
    for width, offset in zip(WIDTHS, GROUP_OFFSETS, strict=True):
        for block in range(4):
            for token in range(8):
                start = offset + block * PHYSICAL_STRIDE + token * 16
                mask[start : start + width] = b"\x01" * width

    if command_q.get(timeout=60) != "verify":
        raise RuntimeError("missing first exporter verification command")
    verify(flat, views, 64, 0)
    result_q.put(("verified", 0, rank))

    if command_q.get(timeout=60) != "release":
        raise RuntimeError("missing first exporter release command")
    for wrapper in wrappers:
        wrapper.close()
    wrappers.clear()
    views.clear()
    del flat
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(rank)
    result_q.put(("released", 0, rank))

    if command_q.get(timeout=60) != "re-register":
        raise RuntimeError("missing re-register command")
    flat, views, wrappers = allocate(64 + rank * 4)
    publish(wrappers)

    if command_q.get(timeout=60) != "verify":
        raise RuntimeError("missing second exporter verification command")
    verify(flat, views, 96, 1)
    result_q.put(("verified", 1, rank))

    if command_q.get(timeout=60) != "close":
        raise RuntimeError("missing exporter close command")
    for wrapper in wrappers:
        wrapper.close()
    wrappers.clear()
    views.clear()
    del flat
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(rank)


def _nvml_processes() -> dict[int, dict[str, int]]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    result: dict[int, dict[str, int]] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        pid_text, uuid, memory_text = [part.strip() for part in line.split(",")]
        # torch exposes the UUID body while nvidia-smi prefixes it with "GPU-".
        uuid = uuid.removeprefix("GPU-")
        result.setdefault(int(pid_text), {})[uuid] = int(memory_text)
    return result


def _gpu_memory_used() -> dict[str, int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    result = {}
    for line in output.splitlines():
        uuid, memory_text = [part.strip() for part in line.split(",")]
        result[uuid.removeprefix("GPU-")] = int(memory_text)
    return result


def _wait_for_context_only(
    server_pid: int,
    expected_uuids: set[str],
    mapped: dict[str, int],
    timeout_seconds: float = 10,
) -> dict[str, int]:
    deadline = time.monotonic() + timeout_seconds
    latest: dict[str, int] = {}
    while time.monotonic() < deadline:
        latest = _nvml_processes().get(server_pid, {})
        if set(latest) == expected_uuids and all(
            latest[uuid] <= mapped[uuid] for uuid in expected_uuids
        ):
            return latest
        time.sleep(0.1)
    raise RuntimeError(
        f"server PID {server_pid} did not retain bounded context-only residency: "
        f"mapped {mapped}, got {latest}"
    )


def _wait_for_imported_memory_release(
    mapped: dict[str, int],
    timeout_seconds: float = 10,
) -> dict[str, int]:
    deadline = time.monotonic() + timeout_seconds
    latest: dict[str, int] = {}
    while time.monotonic() < deadline:
        latest = _gpu_memory_used()
        if all(
            mapped[uuid] - latest[uuid] >= max(1, ALLOC_MIB - 1)
            for uuid in mapped
        ):
            return latest
        time.sleep(0.1)
    raise RuntimeError(
        "imported memory released check failed: "
        f"mapped={mapped}, after={latest}"
    )


def _wait_for_gpu_baseline(
    baseline: dict[str, int],
    timeout_seconds: float = 10,
) -> dict[str, int]:
    deadline = time.monotonic() + timeout_seconds
    latest: dict[str, int] = {}
    while time.monotonic() < deadline:
        latest = _gpu_memory_used()
        if all(latest[uuid] <= used + 16 for uuid, used in baseline.items()):
            return latest
        time.sleep(0.1)
    raise RuntimeError(f"GPU memory did not return to baseline: {baseline} -> {latest}")


def native_four_gpu_proof() -> None:
    import torch

    if torch.cuda.device_count() < 4:
        raise RuntimeError("native verifier requires four visible CUDA GPUs")
    gpu_baseline = _gpu_memory_used()
    ctx = mp.get_context("spawn")
    server_commands = ctx.Queue()
    server_results = ctx.Queue()
    server = ctx.Process(
        target=_server, args=(server_commands, server_results), name="lmcache-server-proof"
    )
    server.start()
    kind, server_pid = server_results.get(timeout=60)
    assert kind == "server_baseline"
    server_baseline = _nvml_processes().get(server_pid, {})
    if len(server_baseline) != 1:
        raise RuntimeError(
            f"server baseline is not a single GPU0 context: {server_baseline}"
        )

    registration_q = ctx.Queue()
    exporter_results = ctx.Queue()
    exporter_commands = [ctx.Queue() for _ in range(4)]
    exporters = [
        ctx.Process(
            target=_exporter,
            args=(rank, registration_q, exporter_commands[rank], exporter_results),
            name=f"tp-rank-{rank}",
        )
        for rank in range(4)
    ]
    for process in exporters:
        process.start()

    registrations = [registration_q.get(timeout=60) for _ in range(4)]
    registrations.sort()
    allocated_snapshot = _nvml_processes()
    for rank, exporter_pid, uuid, encoded in registrations:
        visible = set(allocated_snapshot.get(exporter_pid, {}))
        if visible != {uuid}:
            raise RuntimeError(
                f"TP{rank} created contexts on unexpected GPUs: {sorted(visible)}"
            )

    partial_wrappers = pickle.loads(registrations[-1][3])
    partial_wrappers[-1].handle = partial_wrappers[-1].handle._replace(
        broker_token="intentionally-invalid"
    )
    server_commands.put(("partial_registration", pickle.dumps(partial_wrappers)))
    assert server_results.get(timeout=60) == ("partial_registration_clean", 0, 0)

    for rank, _exporter_pid, _uuid, encoded in registrations:
        server_commands.put((rank, encoded))

    kind, ready_pid, allocation_count, alias_refcount = server_results.get(timeout=60)
    assert kind == "server_ready" and ready_pid == server_pid
    assert allocation_count == 4 and alias_refcount == 16
    mapped_snapshot = _nvml_processes()
    server_gpus = mapped_snapshot.get(server_pid, {})
    expected_uuids = {registration[2] for registration in registrations}
    if set(server_gpus) != expected_uuids:
        raise RuntimeError("one server PID is not mapped on GPUs 0-3")
    first_mapped_gpu_memory = _gpu_memory_used()

    server_commands.put("bidirectional")
    assert server_results.get(timeout=60) == ("bidirectional", 0)
    for queue in exporter_commands:
        queue.put("verify")
    exporter_status = sorted(exporter_results.get(timeout=60) for _ in range(4))
    assert exporter_status == [("verified", 0, rank) for rank in range(4)]

    server_commands.put("close")
    assert server_results.get(timeout=60) == ("unregistered", 0, 0)
    first_unregistered = _wait_for_context_only(
        server_pid, expected_uuids, server_gpus
    )
    for queue in exporter_commands:
        queue.put("release")
    exporter_status = sorted(exporter_results.get(timeout=60) for _ in range(4))
    assert exporter_status == [("released", 0, rank) for rank in range(4)]
    first_gpu_unregistered = _wait_for_imported_memory_release(
        first_mapped_gpu_memory
    )

    # Re-register fresh allocations from the same four live exporter processes
    # without restarting the server, then repeat transfer and cleanup.
    for queue in exporter_commands:
        queue.put("re-register")
    registrations_again = [registration_q.get(timeout=60) for _ in range(4)]
    registrations_again.sort()
    for rank, _exporter_pid, _uuid, encoded in registrations_again:
        server_commands.put((rank, encoded))
    kind, ready_pid, allocation_count, alias_refcount = server_results.get(timeout=60)
    assert kind == "server_re_registered" and ready_pid == server_pid
    assert allocation_count == 4 and alias_refcount == 16
    re_registered_snapshot = _nvml_processes().get(server_pid, {})
    if set(re_registered_snapshot) != expected_uuids:
        raise RuntimeError("re-register did not remap one server PID on GPUs 0-3")
    second_mapped_gpu_memory = _gpu_memory_used()

    server_commands.put("bidirectional")
    assert server_results.get(timeout=60) == ("bidirectional", 1)
    for queue in exporter_commands:
        queue.put("verify")
    exporter_status = sorted(exporter_results.get(timeout=60) for _ in range(4))
    assert exporter_status == [("verified", 1, rank) for rank in range(4)]

    server_commands.put("final_close")
    assert server_results.get(timeout=60) == ("final_unregistered", 0, 0)
    final_unregistered = _wait_for_context_only(
        server_pid, expected_uuids, re_registered_snapshot
    )

    for queue in exporter_commands:
        queue.put("close")
    for process in exporters:
        process.join(timeout=30)
    if any(process.exitcode != 0 for process in exporters):
        raise RuntimeError("bounded four-GPU exporter child failed")
    final_gpu_unregistered = _wait_for_imported_memory_release(
        second_mapped_gpu_memory
    )
    if server.exitcode is not None:
        raise RuntimeError("server did not remain running through lifecycle proof")
    server_commands.put("exit")
    server.join(timeout=30)
    if server.exitcode != 0:
        raise RuntimeError("bounded four-GPU verifier child failed")
    _wait_for_gpu_baseline(gpu_baseline)
    print(
        json.dumps(
            {
                "status": "ok",
                "server_pid": server_pid,
                "gpus": sorted(expected_uuids),
                "allocation_bytes_per_gpu": ALLOC_BYTES,
                "bidirectional": True,
                "padding_canary": True,
                "registration_count": 0,
                "alias_refcount": 0,
                "partial_registration_cleanup": True,
                "first_unregister_context_only": first_unregistered,
                "first_unregister_gpu_memory": first_gpu_unregistered,
                "re-register": True,
                "final_unregister_context_only": final_unregistered,
                "final_unregister_gpu_memory": final_gpu_unregistered,
                "server remains running": True,
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-check", action="store_true")
    parser.add_argument("--native-four-gpu", action="store_true")
    parser.add_argument("--cross-container-broker-exporter", action="store_true")
    parser.add_argument("--cross-container-broker-importer", action="store_true")
    args = parser.parse_args()
    if args.build_check:
        build_check()
    if args.native_four_gpu:
        native_four_gpu_proof()
    if args.cross_container_broker_exporter:
        cross_container_broker_exporter()
    if args.cross_container_broker_importer:
        cross_container_broker_importer()
    if not any(
        (
            args.build_check,
            args.native_four_gpu,
            args.cross_container_broker_exporter,
            args.cross_container_broker_importer,
        )
    ):
        parser.error("select --build-check or --native-four-gpu")


if __name__ == "__main__":
    main()
