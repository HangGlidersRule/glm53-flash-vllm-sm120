#!/usr/bin/env python3
"""Mechanical verifier for the sanitized public D10 checkpoint."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    "README.md",
    "SUPPORT_THREAD.md",
    "PROVENANCE.md",
    "VALIDATION.md",
    "BUILD.md",
    "LICENSES.md",
    ".gitignore",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "checkpoint.json",
    "examples/launch-d10.sh",
    "scripts/verify-public-checkpoint.py",
)

REQUIRED_SOURCES = (
    "docker/glm53-flash/b12x-owned/Dockerfile",
    "docker/glm53-flash/b12x-owned/patch_vllm_cutlass.py",
    "docker/glm53-flash/b12x-owned/patch_vllm_fp8_ignore.py",
    "docker/glm53-flash/b12x-owned/patch_vllm_linear_fallback.py",
    "docker/glm53-flash/b12x-owned/patch_vllm_sparse_workspace.py",
    "docker/glm53-flash/cache-seqlens-overlay/patch_vllm_cache_seqlens.py",
    "docker/glm53-flash/mtp-b12x-overlay/patch_vllm_mtp_b12x.py",
    "docker/glm53-flash/official-lmcache-port/source-manifest.json",
    "docker/glm53-flash/official-lmcache-port/cumem_shareable_interposer.c",
    "docker/glm53-flash/official-lmcache-port/verify_cumem_ipc.py",
    "docker/glm53-flash/lmcache-dcp-layout-overlay/dcp_layout.py",
    "docker/glm53-flash/mtp3-dcp-metadata-overlay/patch_vllm_mtp3_dcp_metadata.py",
    "docker/glm53-flash/truthful-full-piecewise-overlay/patch_vllm_truthful_graph_dispatch.py",
    "docker/glm53-flash/gdn-metadata-arena-overlay/patch_vllm_gdn_metadata_arena.py",
    "docker/glm53-flash/pooled-selector-graph-overlay/patch_vllm_pooled_selector_graph.py",
    "docker/glm53-flash/capability-gate-overlay/patch_vllm_glm53_capability_gate.py",
)

EXPECTED = {
    "source": "96598dc29401c1254e1c6702a2f0d773747d073a",
    "local_image": "sha256:3d4b98348b854f1f9cc4391bf81bcd05ea8f7dceb32c3abccd7fb88906263a35",
    "root_image": "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883",
    "model": "3f1971b7b5f7a528c9c4ef6212c8785298a8c24a",
    "vllm": "479f2eef391516a6e5aedafc5783867b6b77ade9",
    "b12x": "2fcf23a0ce269be27b2e03fece73d46e90e6aeea",
    "flashinfer": "1ac6942776b383c6b03c7a5805a22e72a3e3349f",
    "cutlass": "6c65a175668952f09bcbf66cb97a8de1b734b4a0",
    "lmcache": "3e11b8ed191631e6f098b8038235823f1a410b24",
}

FORBIDDEN_LITERAL_PARTS = (
    ("/home", "/svcadmin"),
    ("da-", "aihost"),
    ("Apple", "-Federal", "-Credit", "-Union"),
    ("Bif", "rost"),
    ("ds4-", "infernal"),
)

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\bAuthorization\s*:\s*Bearer\s+\S+"),
    re.compile(r"(?i)https?://[^/\s:@]+:[^/\s@]+@"),
)

PRIVATE_IP_PATTERNS = (
    re.compile(r"\b10(?:\.\d{1,3}){3}\b"),
    re.compile(r"\b192\.168(?:\.\d{1,3}){2}\b"),
    re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}\b"),
)

TEXT_SUFFIXES = {
    "",
    ".c",
    ".cfg",
    ".conf",
    ".dockerignore",
    ".env",
    ".gitignore",
    ".json",
    ".md",
    ".patch",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


class VerificationError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def iter_public_files() -> Iterable[Path]:
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[0] in {".git", ".pytest_cache"}:
            continue
        if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        yield path


def text_files() -> Iterable[tuple[Path, str]]:
    for path in iter_public_files():
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            "Dockerfile",
            "Dockerfile.backpressure",
            "Dockerfile.cumem-ipc",
        }:
            continue
        try:
            yield path, path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise VerificationError(f"text-like file is not UTF-8: {path}") from exc


def validate_required_files() -> None:
    for relative in (*REQUIRED_FILES, *REQUIRED_SOURCES):
        path = ROOT / relative
        require(path.is_file(), f"required source file missing: {relative}")


def validate_checkpoint() -> None:
    path = ROOT / "checkpoint.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    require(value["schema_version"] == 1, "unsupported checkpoint schema")
    require(value["status"] == "experimental-community-derivative", "bad status")
    require(value["official"] is False, "checkpoint cannot claim official status")
    require(value["recommended"] is False, "checkpoint cannot be recommended")
    require(value["source"]["checkpoint_commit"] == EXPECTED["source"], "source mismatch")
    require(
        value["image"]["local_immutable_id"] == EXPECTED["local_image"],
        "local image ID mismatch",
    )
    require(
        value["image"]["public_registry_reference"] == "Not published",
        "public image must remain unpublished",
    )
    require(value["image"]["root_runtime_id"] == EXPECTED["root_image"], "root mismatch")
    require(value["model"]["revision"] == EXPECTED["model"], "model revision mismatch")
    for component in ("vllm", "b12x", "flashinfer", "cutlass"):
        require(
            value["components"][component]["commit"] == EXPECTED[component],
            f"{component} commit mismatch",
        )
    require(
        value["components"]["lmcache"]["source_commit"] == EXPECTED["lmcache"],
        "LMCache source mismatch",
    )
    require(
        value["tested_configuration"]["max_model_len"] == 1_048_576,
        "max model length is not exact",
    )
    require(
        value["tested_configuration"]["max_num_seqs"] == 4,
        "integrated tested max_num_seqs must be four",
    )
    require(
        value["validation"]["source_d10_static_tests"]["ran_in_public_export"] is False,
        "source test result cannot be attributed to public export",
    )

    commit_keys = {"commit", "checkpoint_commit", "revision", "source_commit"}

    def walk(node: Any, path_parts: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in commit_keys:
                    require(
                        isinstance(child, str)
                        and re.fullmatch(r"[0-9a-f]{40}", child) is not None,
                        f"invalid git SHA at {'.'.join((*path_parts, key))}",
                    )
                if key.endswith("_id") and isinstance(child, str) and child.startswith("sha256:"):
                    require(
                        re.fullmatch(r"sha256:[0-9a-f]{64}", child) is not None,
                        f"invalid image SHA at {'.'.join((*path_parts, key))}",
                    )
                walk(child, (*path_parts, key))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, (*path_parts, str(index)))

    walk(value)


def validate_text() -> None:
    forbidden = tuple("".join(parts) for parts in FORBIDDEN_LITERAL_PARTS)
    failures: list[str] = []
    for path, text in text_files():
        relative = path.relative_to(ROOT)
        for literal in forbidden:
            if literal.lower() in text.lower():
                failures.append(f"{relative}: forbidden private string")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                failures.append(f"{relative}: possible secret matching {pattern.pattern!r}")
        for pattern in PRIVATE_IP_PATTERNS:
            if pattern.search(text):
                failures.append(f"{relative}: private IPv4 address")
    require(not failures, "\n".join(failures))


def validate_documented_identity() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    support = (ROOT / "SUPPORT_THREAD.md").read_text(encoding="utf-8")
    provenance = (ROOT / "PROVENANCE.md").read_text(encoding="utf-8")
    validation = (ROOT / "VALIDATION.md").read_text(encoding="utf-8")
    for document, name in (
        (readme, "README"),
        (support, "support thread"),
        (provenance, "provenance"),
    ):
        require(EXPECTED["local_image"] in document, f"{name} lacks local image ID")
        require("Not published" in document, f"{name} overstates image availability")
    require("333 passed" in readme, "README lacks source static-test result")
    require("ran_in_public_export" not in readme, "README exposes metadata internals")
    require("approximately 22 tok/s" in validation, "C1 regression is missing")
    require("not a final performance claim" in validation, "benchmark non-claim missing")


def main() -> int:
    try:
        validate_required_files()
        validate_checkpoint()
        validate_text()
        validate_documented_identity()
    except (KeyError, json.JSONDecodeError, VerificationError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    count = sum(1 for _ in iter_public_files())
    print(f"PASS: public checkpoint verified ({count} files inspected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
