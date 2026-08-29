#!/usr/bin/env python3
"""Remove a stale full-logits allocation from B12X workspace profiling."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RELATIVE = Path("vllm/models/deepseek_v4/nvidia/b12x_indexer.py")
BEFORE_SHA256 = "ea8bdd2bd23f61811001a879623218f4a6c678f1e566946f1d6098d3e01f688d"
AFTER_SHA256 = "85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf"

OLD = """\
        torch.empty(
            (max(q_rows, 1), max(self.max_model_len, 1)),
            dtype=torch.float32,
            device=q.device,
        )
"""


def patch(root: Path) -> str:
    path = root / RELATIVE
    before = path.read_bytes()
    actual = hashlib.sha256(before).hexdigest()
    if actual != BEFORE_SHA256:
        raise RuntimeError(f"{RELATIVE} sha256 {actual}, expected {BEFORE_SHA256}")
    text = before.decode()
    if text.count(OLD) != 1:
        raise RuntimeError("profile-workspace patch anchor is not unique")
    path.write_text(text.replace(OLD, ""))
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    if after != AFTER_SHA256:
        raise RuntimeError(f"{RELATIVE} patched sha256 {after}, expected {AFTER_SHA256}")
    return after


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    args = parser.parse_args()
    print(patch(args.source_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
