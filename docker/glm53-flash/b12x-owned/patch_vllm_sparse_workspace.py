#!/usr/bin/env python3
"""Bound B12X sparse-MLA plan batch metadata by scheduler request capacity."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RELATIVE = Path("vllm/v1/attention/backends/mla/b12x_mla_sparse.py")
BEFORE_SHA256 = "c887149aea69f9cd5f4bde330a8cea06258f6a079d5eb7fd550ddf0cd7f66c78"

OLD = """\
                mode=mode,
                max_batch=self._max_tokens,
                max_chunks_per_row=max(1, (self._topk_tokens + 63) // 64),
"""

NEW = """\
                mode=mode,
                # ``max_batch`` is request metadata capacity, not query-row
                # capacity.  Using max_num_batched_tokens here makes the plan
                # workspace grow quadratically and requested 17 GiB/GPU for
                # the 8192-token profile even though it admits only 8 requests.
                max_batch=self._max_seqs,
                max_chunks_per_row=max(1, (self._topk_tokens + 63) // 64),
"""


def patch(root: Path) -> str:
    path = root / RELATIVE
    before = path.read_bytes()
    actual = hashlib.sha256(before).hexdigest()
    if actual != BEFORE_SHA256:
        raise RuntimeError(f"{RELATIVE} sha256 {actual}, expected {BEFORE_SHA256}")
    text = before.decode()
    if text.count(OLD) != 1:
        raise RuntimeError("sparse-workspace patch anchor is not unique")
    path.write_text(text.replace(OLD, NEW))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    args = parser.parse_args()
    print(patch(args.source_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
