#!/usr/bin/env python3
"""Add a fail-closed, observable GLM graph-dispatch invariant."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
BEFORE_SHA256 = "699ecba3b6cc4a96d32621ee00d078b9dde8f4f82844ac2c5d8ec40c5e81a9e7"
AFTER_SHA256 = "1d086b47d4b10c1a9566ea66a4d6fb8becf676a1ec44be83c9265e72391e103e"

IMPORT_OLD = """\
from vllm.v1.utils import CpuGpuBuffer, record_function_or_nullcontext
"""

IMPORT_NEW = """\
from vllm.v1.utils import (
    CpuGpuBuffer,
    compute_iteration_details,
    record_function_or_nullcontext,
)
"""

UNIFORM_DECODE_OLD = """\
    @staticmethod
    def _is_uniform_decode(
        max_num_scheduled_tokens: int,
        uniform_decode_query_len: int,
        num_tokens: int,
        num_reqs: int,
        force_uniform_decode: bool | None = None,
    ) -> bool:
        \"\"\"
        Checks if it's a decode batch with same amount scheduled tokens
        across all requests.
        \"\"\"
        return (
            (
                (max_num_scheduled_tokens == uniform_decode_query_len)
                and (num_tokens == max_num_scheduled_tokens * num_reqs)
            )
            if force_uniform_decode is None
            else force_uniform_decode
        )
"""

UNIFORM_DECODE_NEW = (
    UNIFORM_DECODE_OLD
    + """

    @staticmethod
    def _compute_force_uniform_decode(
        scheduler_output: "SchedulerOutput",
        is_hybrid: bool,
    ) -> bool | None:
        \"\"\"
        Compute `force_uniform_decode` for the current iteration.

        For hybrid models, a batch that still contains any context (prefill)
        request must not be classified as a uniform decode batch, otherwise the
        prefill tokens would be misclassified as decode tokens. Non-hybrid models
        defer to the default heuristic.
        \"\"\"
        if not is_hybrid:
            return None
        iteration_details = compute_iteration_details(scheduler_output)
        if iteration_details.num_ctx_requests > 0:
            return False
        return None
"""
)

DISPATCH_CALL_OLD = """\
            (
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
                cudagraph_stats,
            ) = self._determine_batch_execution_and_padding(
"""

DISPATCH_CALL_NEW = """\
            force_uniform_decode = self._compute_force_uniform_decode(
                scheduler_output, self.model_config.is_hybrid
            )

            (
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
                cudagraph_stats,
            ) = self._determine_batch_execution_and_padding(
"""

FORCE_CALL_OLD = """\
                allow_microbatching=self._allow_microbatching(
                    num_reqs, num_scheduled_tokens_np
                ),
            )
"""

FORCE_CALL_NEW = """\
                allow_microbatching=self._allow_microbatching(
                    num_reqs, num_scheduled_tokens_np
                ),
                force_uniform_decode=force_uniform_decode,
            )
"""

DISPATCH_RESULT_OLD = """\
            (
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
                cudagraph_stats,
            ) = self._determine_batch_execution_and_padding(
                num_tokens=num_tokens_unpadded,
                num_reqs=num_reqs,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                max_num_scheduled_tokens=max_num_scheduled_tokens,
                use_cascade_attn=cascade_attn_prefix_lens is not None,
                num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),
                allow_microbatching=self._allow_microbatching(
                    num_reqs, num_scheduled_tokens_np
                ),
                force_uniform_decode=force_uniform_decode,
            )

"""

EXISTING_DEBUG_LOG = """\
            logger.debug(
                "Running batch with cudagraph_mode: %s, batch_descriptor: %s, "
                "should_ubatch: %s, num_tokens_across_dp: %s",
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
            )
"""

ROUTE_GUARD_BODY = """\
if (
    force_uniform_decode is False
    and cudagraph_mode == CUDAGraphMode.FULL
):
    raise RuntimeError(
        "GLM prefill or mixed batch was dispatched to a FULL decode graph"
    )
route = (
    "prefill-or-mixed"
    if force_uniform_decode is False
    else "uniform-decode"
)
logger.info(
    "GLM53_CUDAGRAPH_DISPATCH route=%s mode=%s "
    "num_tokens=%s num_reqs=%s",
    route,
    cudagraph_mode,
    batch_desc.num_tokens,
    batch_desc.num_reqs,
)
"""

ROUTE_GUARD_INDENTED = "\n".join(
    f"            {line}" if line else "" for line in ROUTE_GUARD_BODY.splitlines()
) + "\n\n"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patched_text(text: str) -> str:
    for old, new in (
        (IMPORT_OLD, IMPORT_NEW),
        (UNIFORM_DECODE_OLD, UNIFORM_DECODE_NEW),
        (DISPATCH_CALL_OLD, DISPATCH_CALL_NEW),
        (FORCE_CALL_OLD, FORCE_CALL_NEW),
    ):
        if text.count(old) != 1:
            raise RuntimeError("prompt-state patch anchor is not unique")
        text = text.replace(old, new)
    anchor = DISPATCH_RESULT_OLD + EXISTING_DEBUG_LOG
    if text.count(anchor) != 1:
        raise RuntimeError("graph-dispatch patch anchor is not unique")
    replacement = DISPATCH_RESULT_OLD + ROUTE_GUARD_INDENTED + EXISTING_DEBUG_LOG
    return text.replace(anchor, replacement)


def patch(root: Path) -> str:
    source = root / RUNNER_RELATIVE
    if not source.is_file():
        raise RuntimeError(f"missing vLLM source: {source}")
    before = source.read_bytes()
    actual = _digest(before)
    if actual != BEFORE_SHA256:
        raise RuntimeError(
            f"unexpected {RUNNER_RELATIVE} sha256 {actual}; expected {BEFORE_SHA256}"
        )
    source.write_text(patched_text(before.decode()))
    after = _digest(source.read_bytes())
    if after != AFTER_SHA256:
        raise RuntimeError(
            f"unexpected patched {RUNNER_RELATIVE} sha256 {after}; "
            f"expected {AFTER_SHA256}"
        )
    return after


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(f"{RUNNER_RELATIVE}={patch(args.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
