#!/usr/bin/env python3
"""Patch GLM MTP DCP metadata fusion and uniform-decode classification."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

B12X_RELATIVE = Path("vllm/v1/attention/backends/mla/b12x_mla_sparse.py")
RUNNER_RELATIVE = Path("vllm/v1/worker/gpu_model_runner.py")
BEFORE_SHA256 = {
    B12X_RELATIVE: "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4",
    RUNNER_RELATIVE: "699ecba3b6cc4a96d32621ee00d078b9dde8f4f82844ac2c5d8ec40c5e81a9e7",
}
AFTER_SHA256 = {
    B12X_RELATIVE: "93b26f69fc42389c23e5049fa3eff7b90f9cb0d2013934fdfec85d69985b0db6",
    RUNNER_RELATIVE: "c544542178d9056323d1968700cd913935ac0078ac994c69ebd27da606158ec7",
}

B12X_OLD = """\
        self.supports_draft_decode_metadata_update = (
            self.requires_glm_next_selector_metadata
        )
"""

B12X_NEW = """\
        self.supports_draft_decode_metadata_update = (
            self.requires_glm_next_selector_metadata and self.dcp_world_size == 1
        )
"""

RUNNER_OLD = """\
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

RUNNER_NEW = """\
    def _is_uniform_decode(
        self,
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
        if force_uniform_decode is not None:
            return force_uniform_decode
        if not (
            max_num_scheduled_tokens == uniform_decode_query_len
            and num_tokens == max_num_scheduled_tokens * num_reqs
        ):
            return False
        # Shape alone can alias a K+1-token prefill to speculative decode.
        # Only requests already past their prompt may reuse the decode graph.
        input_batch = self.input_batch
        return bool(
            (
                input_batch.num_computed_tokens_cpu[:num_reqs]
                >= input_batch.num_prompt_tokens[:num_reqs]
            ).all()
        )
"""

REPLACEMENTS = {
    B12X_RELATIVE: (B12X_OLD, B12X_NEW),
    RUNNER_RELATIVE: (RUNNER_OLD, RUNNER_NEW),
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patch(root: Path) -> dict[Path, str]:
    results: dict[Path, str] = {}
    for relative, (old, new) in REPLACEMENTS.items():
        source = root / relative
        if not source.is_file():
            raise RuntimeError(f"missing vLLM source: {source}")
        before = source.read_bytes()
        actual = _digest(before)
        expected = BEFORE_SHA256[relative]
        if actual != expected:
            raise RuntimeError(
                f"unexpected {relative} sha256 {actual}; expected {expected}"
            )
        text = before.decode()
        if text.count(old) != 1:
            raise RuntimeError(f"patch anchor is not unique in {relative}")
        source.write_text(text.replace(old, new))
        after = _digest(source.read_bytes())
        if after != AFTER_SHA256[relative]:
            raise RuntimeError(
                f"unexpected patched {relative} sha256 {after}; "
                f"expected {AFTER_SHA256[relative]}"
            )
        results[relative] = after
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for relative, digest in patch(args.root).items():
        print(f"{relative}={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
