from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[2]
ADMISSION = (
    ROOT
    / "docker/glm53-flash/official-lmcache-port/payload/site-packages"
    / "lmcache/v1/distributed/admission.py"
)
LMCACHE = ADMISSION.parents[2]
L1_MANAGER = LMCACHE / "v1/distributed/l1_manager.py"
STORAGE_MANAGER = LMCACHE / "v1/distributed/storage_manager.py"
CONFIG = LMCACHE / "v1/distributed/config.py"
EVICTION = LMCACHE / "v1/distributed/storage_controllers/eviction_controller.py"
SERVER_TRANSFER = LMCACHE / "v1/multiprocess/modules/server_transfer.py"
SHM = LMCACHE / "v1/multiprocess/transfer_context/shm.py"
ASYNC = LMCACHE / "v1/multiprocess/transfer_context/async_engine_driven.py"
ENGINE_TRANSFER = LMCACHE / "v1/multiprocess/modules/engine_driven_transfer.py"
THIN_DOCKERFILE = (
    ROOT / "docker/glm53-flash/official-lmcache-port/Dockerfile.backpressure"
)
VERIFIER = ROOT / "docker/glm53-flash/official-lmcache-port/verify_image.py"


@cache
def _load_admission():
    spec = spec_from_file_location("lmcache_admission_under_test", ADMISSION)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeAtomicStore:
    """Small object-count model of the atomic hybrid L1 admission path."""

    def __init__(self, capacity: int, resident: int) -> None:
        self.capacity = capacity
        self.resident = {f"old-{i}" for i in range(resident)}
        self.pending: set[str] = set()
        self.readable: set[str] = set(self.resident)
        self._condition = threading.Condition()
        self._generation = 0
        self._shutdown = False
        self.abort_count = 0
        self.eviction_requests = 0
        self.wait_calls = 0

    def generation(self) -> int:
        with self._condition:
            return self._generation

    def attempt(self, groups: list[list[str]]):
        admission = _load_admission()
        reserved: list[str] = []
        with self._condition:
            for group in groups:
                for key in group:
                    if key in self.readable:
                        continue
                    if key in self.pending:
                        self._abort(reserved)
                        return admission.AdmissionAttempt.failure(
                            admission.AdmissionFailure.CONFLICT
                        )
                    if len(self.resident) + len(self.pending) >= self.capacity:
                        self._abort(reserved)
                        return admission.AdmissionAttempt.failure(
                            admission.AdmissionFailure.CAPACITY
                        )
                    self.pending.add(key)
                    reserved.append(key)
        return admission.AdmissionAttempt.success(tuple(reserved))

    def _abort(self, keys: list[str]) -> None:
        if keys:
            self.abort_count += 1
        for key in keys:
            self.pending.discard(key)

    def request_eviction(self) -> None:
        with self._condition:
            self.eviction_requests += 1
            victims = sorted(self.resident)[:16]
            for key in victims:
                self.resident.remove(key)
                self.readable.discard(key)
            if victims:
                self._generation += 1
                self._condition.notify_all()

    def wait(self, generation: int, timeout: float):
        admission = _load_admission()
        with self._condition:
            self.wait_calls += 1
            self._condition.wait_for(
                lambda: self._generation != generation or self._shutdown,
                timeout=timeout,
            )
            if self._shutdown:
                return admission.AdmissionWaitResult.SHUTDOWN, self._generation
            if self._generation != generation:
                return admission.AdmissionWaitResult.CHANGED, self._generation
            return admission.AdmissionWaitResult.TIMEOUT, self._generation

    def commit(self, keys: tuple[str, ...]) -> None:
        with self._condition:
            for key in keys:
                assert key in self.pending
                self.pending.remove(key)
                self.resident.add(key)
                self.readable.add(key)

    def shutdown(self) -> None:
        with self._condition:
            self._shutdown = True
            self._condition.notify_all()


def _reserve(store: FakeAtomicStore, groups: list[list[str]], timeout: float = 0.5):
    admission = _load_admission()
    return admission.reserve_with_eviction_backpressure(
        attempt=lambda: store.attempt(groups),
        get_generation=store.generation,
        request_eviction=store.request_eviction,
        wait_for_change=store.wait,
        timeout_seconds=timeout,
        retry_wait_seconds=0.01,
    )


def test_single_group_backward_compatibility():
    admission = _load_admission()
    store = FakeAtomicStore(capacity=4, resident=0)
    outcome = _reserve(store, [["new"]])
    assert outcome.failure is None
    assert outcome.value == ("new",)
    assert outcome.retries == 0
    assert outcome.waited is False
    assert admission.AdmissionFailure.CAPACITY.value == "capacity"


def test_hybrid_four_group_store_succeeds_after_eviction_atomically():
    store = FakeAtomicStore(capacity=8, resident=7)
    outcome = _reserve(store, [[f"g{i}"] for i in range(4)])
    assert outcome.failure is None
    assert set(outcome.value) == {f"g{i}" for i in range(4)}
    assert outcome.retries >= 1
    assert outcome.waited
    assert store.abort_count == 1
    assert not (set(outcome.value) & store.resident)
    store.commit(outcome.value)
    assert set(outcome.value) <= store.readable
    assert not store.pending


def test_non_capacity_failure_is_immediate_and_does_not_evict():
    store = FakeAtomicStore(capacity=8, resident=0)
    store.pending.add("duplicate")
    started = time.monotonic()
    outcome = _reserve(store, [["duplicate"]], timeout=1.0)
    assert outcome.failure.value == "conflict"
    assert outcome.retries == 0
    assert not outcome.waited
    assert store.eviction_requests == 0
    assert time.monotonic() - started < 0.2


def test_capacity_timeout_is_bounded_and_structured():
    admission = _load_admission()
    store = FakeAtomicStore(capacity=1, resident=1)
    store.request_eviction = lambda: None  # type: ignore[method-assign]
    started = time.monotonic()
    outcome = _reserve(store, [["new"]], timeout=0.04)
    elapsed = time.monotonic() - started
    assert outcome.failure is admission.AdmissionFailure.TIMEOUT
    assert outcome.value is None
    assert outcome.waited
    assert outcome.retries >= 1
    assert 0.03 <= elapsed < 0.3
    assert not store.pending


def test_shutdown_wakes_waiter_without_retrying():
    admission = _load_admission()
    store = FakeAtomicStore(capacity=1, resident=1)
    store.request_eviction = lambda: None  # type: ignore[method-assign]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_reserve, store, [["new"]], 1.0)
        deadline = time.monotonic() + 0.5
        while store.wait_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        store.shutdown()
        outcome = future.result(timeout=0.5)
    assert outcome.failure is admission.AdmissionFailure.SHUTDOWN
    assert outcome.retries == 0
    assert not store.pending


def test_reap_and_server_close_abort_orphaned_shm_writes():
    engine = ENGINE_TRANSFER.read_text()
    release = engine[
        engine.index("def _release_entry(") : engine.index(
            "@staticmethod", engine.index("def _release_entry(")
        )
    ]
    close = engine[
        engine.index("def close(") : engine.index(
            "def touch_instance(", engine.index("def close(")
        )
    ]
    assert "storage_manager.abort_write(obj_keys)" in release
    assert "storage_manager.finish_write(obj_keys)" not in release
    assert "entries = list(self._engine_driven_contexts.items())" in close
    assert "self._release_entry(instance_id, entry)" in close


def test_four_concurrent_ranks_retry_after_nearly_full_watermark():
    store = FakeAtomicStore(capacity=80, resident=69)  # 86.25% occupied
    barrier = threading.Barrier(4)

    def rank_store(rank: int):
        barrier.wait()
        groups = [[f"rank-{rank}-group-{group}"] for group in range(4)]
        outcome = _reserve(store, groups, timeout=1.0)
        if outcome.failure is None:
            store.commit(outcome.value)
        return outcome

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(rank_store, range(4)))

    assert all(outcome.failure is None for outcome in outcomes)
    assert all(len(outcome.value) == 4 for outcome in outcomes)
    committed = {key for outcome in outcomes for key in outcome.value}
    assert committed <= store.readable
    assert len(committed) == 16
    assert not store.pending
    assert store.abort_count >= 1
    assert store.eviction_requests >= 1


def test_production_path_preserves_failure_reason_and_waits_without_l1_lock():
    storage = STORAGE_MANAGER.read_text()
    server = SERVER_TRANSFER.read_text()
    l1 = L1_MANAGER.read_text()
    eviction = EVICTION.read_text()
    assert "def reserve_write_detailed(" in storage
    assert "L1Error.OUT_OF_MEMORY" in server
    assert "AdmissionFailure.CAPACITY" in server
    assert "AdmissionFailure.CONFLICT" in server
    assert "abort_write(all_reserved_keys)" in server
    assert "reserve_with_eviction_backpressure(" in server
    assert "threading.Condition()" in l1
    assert "self._capacity_condition.wait_for(" in l1
    assert "self._lock" not in l1[
        l1.index("def wait_for_capacity_change(") : l1.index(
            "def begin_shutdown("
        )
    ]
    assert "request_immediate_eviction" in eviction
    assert "self._immediate_request.wait(timeout=1.0)" in eviction


def test_timeout_is_configured_structured_and_nonfatal_for_async_worker():
    config = CONFIG.read_text()
    storage = STORAGE_MANAGER.read_text()
    server = SERVER_TRANSFER.read_text()
    shm = SHM.read_text()
    async_worker = ASYNC.read_text()
    assert "store_admission_timeout_seconds: float = 8.0" in config
    assert "--store-admission-timeout-seconds" in config
    assert '"failure_reason": reason' in server
    assert '"capacity_timeout"' in shm
    assert async_worker.index("except StoreAdmissionRejected") < async_worker.index(
        "except Exception", async_worker.index("except StoreAdmissionRejected")
    )
    assert "Skipping async engine-driven cache store" in async_worker
    for metric in (
        "lmcache_mp.l1_admission_waits",
        "lmcache_mp.l1_admission_retries",
        "lmcache_mp.l1_admission_successes_after_eviction",
        "lmcache_mp.l1_admission_exhausted_timeouts",
    ):
        assert metric in storage


def test_thin_image_inherits_native_parent_without_rebuilding_cuda_or_vllm():
    dockerfile = THIN_DOCKERFILE.read_text()
    parent = (
        "sha256:5ad5ee36653fa4e8bd075f0cf523b1024bb42979f1abe38c4e6d09b1bf2721e9"
    )
    assert f"ARG BASE_IMAGE_ID={parent}" in dockerfile
    assert "FROM ${BASE_IMAGE}" in dockerfile
    assert "cuda_ops" not in dockerfile
    assert "vllm/" not in dockerfile
    assert "RUN /usr/local/bin/verify-glm53-official-lmcache-port --build-check" in (
        dockerfile
    )


def test_native_verifier_covers_live_shape_atomicity_locks_and_canaries():
    verifier = VERIFIER.read_text()
    function = verifier[
        verifier.index("def verify_atomic_hybrid_eviction_backpressure(") :
        verifier.index("def verify_engine_driven_pickle_group_semantics(")
    ]
    for contract in (
        "for rank in range(4)",
        "(12, 11, 11, 12)",
        "(561, 561, 561, 528)",
        "used_before / total > 0.85",
        'stats["retries"] > 0',
        "all four groups atomically",
        "SHM round-trip",
        '"write_locked_count"] == 0',
        '"read_locked_count"] == 0',
        "padding canary",
        "pool_size = 2 << 20",
    ):
        assert contract in function
