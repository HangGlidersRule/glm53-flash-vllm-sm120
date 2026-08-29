from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "docker/glm53-flash/gdn-metadata-arena-overlay"
PATCH = LANE / "patch_vllm_gdn_metadata_arena.py"
DOCKERFILE = LANE / "Dockerfile"
BUILD = LANE / "build.sh"
VERIFIER = LANE / "verify_image.py"
BASE_IMAGE_ID = (
    "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
)
BASE_IMAGE_TAG = "glm53-official-fp8-performance:cumem-context-preserving"


def load_patch():
    spec = importlib.util.spec_from_file_location("glm53_gdn_arena_patch", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("num_reqs", "num_tokens", "num_spec"),
    [
        (1, 1, 0),
        (1, 3, 0),
        (1, 4096, 0),
        (1, 32768, 0),
        (8, 8, 0),
        (2, 32768, 0),
        (8, 32, 3),
    ],
)
def test_scheduler_sized_arena_covers_required_shapes(
    num_reqs: int,
    num_tokens: int,
    num_spec: int,
):
    patcher = load_patch()
    capacities = patcher.arena_capacities(
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        num_spec=num_spec,
    )

    assert num_reqs <= capacities.request_rows
    assert num_tokens <= capacities.token_rows
    assert num_reqs + 1 <= capacities.query_start_rows
    assert capacities.state_width == num_spec + 1
    assert capacities.chunk_rows >= 520
    assert capacities.conv_program_rows >= 8208


def test_arena_initialization_owns_every_replay_visible_buffer():
    patcher = load_patch()
    init = patcher.ARENA_INIT_NEW
    for field in (
        "query_start_loc",
        "seq_lens",
        "state_indices",
        "has_initial_state",
        "chunk_indices",
        "chunk_offsets",
        "batch_ptr",
        "token_chunk_offset_ptr",
        "spec_sequence_masks",
        "num_accepted_tokens",
    ):
        assert field in init
    assert "max_num_seqs" in init
    assert "max_num_batched_tokens" in init


def test_runtime_build_only_mutates_preallocated_storage():
    patcher = load_patch()
    build = patcher.BUILD_NEW

    assert ".copy_(" in build
    assert "arena" in build
    assert ".tolist()" not in build
    assert ".cpu()" not in build
    assert "torch.empty(" not in build
    assert "torch.zeros(" not in build
    assert "compute_causal_conv1d_metadata(" not in build
    assert "async_tensor_h2d(" not in build


def test_arena_fails_closed_when_scheduler_geometry_is_exceeded():
    patcher = load_patch()
    capacities = patcher.arena_capacities(
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        num_spec=3,
    )

    with pytest.raises(ValueError, match="request capacity"):
        capacities.require_fits(num_reqs=9, num_tokens=32)
    with pytest.raises(ValueError, match="token capacity"):
        capacities.require_fits(num_reqs=1, num_tokens=32769)


def make_arena(patcher, *, num_spec: int = 3):
    torch = pytest.importorskip("torch")
    namespace = {"torch": torch, "NULL_BLOCK_ID": -1}
    exec(patcher.ARENA_CLASS, namespace)
    return namespace["_PersistentGDNMetadataArena"](
        max_num_seqs=8,
        max_num_batched_tokens=32768,
        num_spec=num_spec,
        device=torch.device("cpu"),
    )


def test_arena_pointers_stay_fixed_across_changed_shapes():
    torch = pytest.importorskip("torch")
    arena = make_arena(load_patch())
    pointers = {
        name: getattr(arena, name).data_ptr()
        for name in (
            "query_start_loc",
            "seq_lens",
            "state_indices",
            "has_initial_state",
            "chunk_indices",
            "chunk_offsets",
            "batch_ptr",
            "token_chunk_offset_ptr",
            "spec_sequence_masks",
            "num_accepted_tokens",
            "spec_query_start_loc",
            "non_spec_query_start_loc",
            "spec_state_indices",
            "non_spec_state_indices",
            "spec_token_indices",
            "non_spec_token_indices",
        )
    }

    changed_shapes = (
        [1],  # C1 / fresh one-token prefill
        [3],
        [4096],
        [32768],
        [1] * 8,  # C8 decode
        [1, 32767],  # mixed decode + prefill
        [4] * 8,  # MTP3 verification rows
        [1, 3, 0, 0, 0, 0, 0, 0],  # padded request rows
        [256, 128, 64, 32],  # DCP4-localized sequence lengths
    )
    for query_lens in changed_shapes:
        starts = torch.tensor(
            [0, *torch.tensor(query_lens).cumsum(0)], dtype=torch.int32
        )
        states = torch.arange(len(query_lens) * 4, dtype=torch.int32).reshape(
            len(query_lens), 4
        )
        arena.stage(arena.query_start_loc, starts)
        arena.stage(
            arena.seq_lens,
            torch.tensor(query_lens, dtype=torch.int32),
            fill=0,
        )
        arena.stage(arena.state_indices, states)
        arena.stage(
            arena.has_initial_state,
            torch.tensor([length == 1 for length in query_lens]),
            fill=False,
        )

        assert pointers == {
            name: getattr(arena, name).data_ptr() for name in pointers
        }
        assert torch.equal(arena.query_start_loc[: starts.numel()], starts)
        assert torch.equal(arena.state_indices[: len(query_lens)], states)


def test_changed_shape_causal_conv_metadata_reuses_storage_and_matches_reference():
    torch = pytest.importorskip("torch")
    arena = make_arena(load_patch(), num_spec=0)
    batch_ptr = arena.batch_ptr.data_ptr()
    offset_ptr = arena.token_chunk_offset_ptr.data_ptr()

    for query_lens in ([1, 3], [8], [17, 9, 0], [32768]):
        starts = torch.tensor(
            [0, *torch.tensor(query_lens).cumsum(0)], dtype=torch.int32
        )
        nums, staged_batch, staged_offsets = arena.stage_causal_conv(starts)
        expected_batch: list[int] = []
        expected_offsets: list[int] = []
        for request, length in enumerate(query_lens):
            programs = (length + 7) // 8
            expected_batch.extend([request] * programs)
            expected_offsets.extend(range(programs))

        count = len(expected_batch)
        assert nums[8]["tot"] == count
        assert staged_batch.data_ptr() == batch_ptr
        assert staged_offsets.data_ptr() == offset_ptr
        assert staged_batch[:count].tolist() == expected_batch
        assert staged_offsets[:count].tolist() == expected_offsets


def test_staged_recurrent_state_and_output_match_eager_reference():
    torch = pytest.importorskip("torch")
    arena = make_arena(load_patch(), num_spec=0)
    inputs = torch.tensor([2.0, 3.0, 5.0, 7.0])
    initial = torch.tensor([11.0, 13.0])
    starts = torch.tensor([0, 1, 4], dtype=torch.int32)
    has_initial = torch.tensor([True, False])

    staged_starts = arena.stage(arena.query_start_loc, starts)
    staged_initial = arena.stage(arena.has_initial_state, has_initial)

    def recurrent(metadata: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = torch.empty_like(inputs)
        final = torch.empty(2)
        for row in range(2):
            state = initial[row] if metadata.has_initial[row] else torch.tensor(0.0)
            begin, end = metadata.starts[row : row + 2].tolist()
            for token in range(begin, end):
                state = state * 0.5 + inputs[token]
                outputs[token] = state
            final[row] = state
        return outputs, final

    eager = recurrent(SimpleNamespace(starts=starts, has_initial=has_initial))
    replay = recurrent(
        SimpleNamespace(starts=staged_starts, has_initial=staged_initial)
    )
    assert torch.equal(replay[0], eager[0])
    assert torch.equal(replay[1], eager[1])


def test_patch_is_hash_gated_and_preserves_fail_closed_capability():
    patcher = load_patch()
    assert patcher.BEFORE_SHA256 == (
        "9472b9f5c08345d030cd492c9e5aff13c56f130b3abcac82483cd83d924fac49"
    )
    assert patcher.AFTER_SHA256 not in {"TO_BE_COMPUTED", "0" * 64}
    assert "AttentionCGSupport.ALWAYS" not in PATCH.read_text()


def test_phase_b_image_is_thin_verified_and_non_deploying():
    dockerfile = DOCKERFILE.read_text()
    build = BUILD.read_text()
    verifier = VERIFIER.read_text()

    assert f"ARG BASE_IMAGE={BASE_IMAGE_TAG}" in dockerfile
    assert f"ARG BASE_IMAGE_ID={BASE_IMAGE_ID}" in dockerfile
    assert dockerfile.count("FROM ${BASE_IMAGE}") == 1
    assert dockerfile.count("\nRUN ") == 1
    assert "\nCOPY " not in dockerfile
    assert "RUN --mount=type=bind" in dockerfile
    assert "patch-glm53-truthful-graph-dispatch" in dockerfile
    assert f'BASE_IMAGE_TAG="{BASE_IMAGE_TAG}"' in build
    assert f'BASE_IMAGE_ID="{BASE_IMAGE_ID}"' in build
    assert "UNIFORM_BATCH" in verifier
    assert "AttentionCGSupport.ALWAYS" not in verifier

    for forbidden in ("pip install", "nvcc", "cmake"):
        assert forbidden not in dockerfile.lower()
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
