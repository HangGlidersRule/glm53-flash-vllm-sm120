#!/usr/bin/env python3
"""Make explicit scaled-MM linear backends shape-selective."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

KERNEL_RELATIVE = Path("vllm/model_executor/kernels/linear/__init__.py")
KERNEL_BEFORE_SHA256 = "d48ed3f9fbca72118df9fea6b5a54771675ec00c734bd12c1bbb6a62727f9529"
KERNEL_AFTER_SHA256 = "bfd0dee4428c0cccdebaf1a4e4f0f05b1aa6be05c4c4f6bfcd39c51b23ca4cf3"

KERNEL_OLD = """\
    if not filtered:
        logger.warning_once(
            "--linear-backend=%s was requested, but no %s kernel exists for "
            "%s layers; falling back to normal kernel selection for this "
            "layer.",
            linear_backend,
            linear_backend,
            layer_desc,
            scope="global",
        )
        return kernels
    return filtered
"""

KERNEL_NEW = """\
    if not filtered:
        logger.warning_once(
            "--linear-backend=%s was requested, but no %s kernel exists for "
            "%s layers; falling back to normal kernel selection for this "
            "layer.",
            linear_backend,
            linear_backend,
            layer_desc,
            scope="global",
        )
        return kernels
    # An explicit backend is a preference for heterogeneous checkpoints, not
    # permission to force an incompatible kernel onto every linear. Try its
    # kernels first, then retain the normal candidates as a per-shape fallback.
    return filtered + [kernel for kernel in kernels if kernel not in filtered]
"""

def replace_exact(path: Path, old: str, new: str, expected_count: int = 1) -> None:
    text = path.read_text()
    count = text.count(old)
    if count != expected_count:
        raise RuntimeError(f"{path}: expected {expected_count} matches, found {count}")
    path.write_text(text.replace(old, new))


def patch(root: Path) -> str:
    kernel = root / KERNEL_RELATIVE
    before = hashlib.sha256(kernel.read_bytes()).hexdigest()
    if before == KERNEL_AFTER_SHA256:
        return before
    if before != KERNEL_BEFORE_SHA256:
        raise RuntimeError(
            f"{kernel}: sha256 {before}, expected {KERNEL_BEFORE_SHA256}"
        )
    replace_exact(kernel, KERNEL_OLD, KERNEL_NEW)
    after = hashlib.sha256(kernel.read_bytes()).hexdigest()
    if after != KERNEL_AFTER_SHA256:
        raise RuntimeError(
            f"{kernel}: patched sha256 {after}, expected {KERNEL_AFTER_SHA256}"
        )
    return after


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} VLLM_ROOT")
    print(patch(Path(sys.argv[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
