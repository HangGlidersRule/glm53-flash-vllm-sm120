from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "scripts/verify-public-checkpoint.py"


def load_verifier():
    spec = importlib.util.spec_from_file_location("public_checkpoint_verifier", VERIFIER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_fixture(tmp_path: Path, verifier) -> Path:
    for relative in (*verifier.REQUIRED_FILES, *verifier.REQUIRED_SOURCES):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source = ROOT / relative
        if source.exists() and source.suffix in {".md", ".json"}:
            target.write_bytes(source.read_bytes())
        else:
            target.write_text("# fixture\n")
    return tmp_path


def test_repository_passes_release_verifier():
    verifier = load_verifier()
    assert verifier.main() == 0


def test_missing_required_source_fails_closed(tmp_path, monkeypatch):
    verifier = load_verifier()
    root = make_fixture(tmp_path, verifier)
    (root / verifier.REQUIRED_SOURCES[0]).unlink()
    monkeypatch.setattr(verifier, "ROOT", root)
    with pytest.raises(verifier.VerificationError, match="required source file missing"):
        verifier.validate_required_files()


def test_checkpoint_rejects_malformed_component_sha(tmp_path, monkeypatch):
    verifier = load_verifier()
    root = make_fixture(tmp_path, verifier)
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    checkpoint["components"]["vllm"]["commit"] = "not-a-sha"
    (root / "checkpoint.json").write_text(json.dumps(checkpoint))
    monkeypatch.setattr(verifier, "ROOT", root)
    with pytest.raises(verifier.VerificationError, match="vllm commit mismatch"):
        verifier.validate_checkpoint()


def test_private_path_scan_is_case_insensitive(tmp_path, monkeypatch):
    verifier = load_verifier()
    root = make_fixture(tmp_path, verifier)
    forbidden = "".join(("/home", "/svcadmin", "/private.log"))
    (root / "leak.txt").write_text(forbidden)
    monkeypatch.setattr(verifier, "ROOT", root)
    with pytest.raises(verifier.VerificationError, match="forbidden private string"):
        verifier.validate_text()


def test_secret_scan_rejects_authorization_header(tmp_path, monkeypatch):
    verifier = load_verifier()
    root = make_fixture(tmp_path, verifier)
    header = "".join(("Author", "ization: Bearer ", "credential-value"))
    (root / "leak.txt").write_text(header)
    monkeypatch.setattr(verifier, "ROOT", root)
    with pytest.raises(verifier.VerificationError, match="possible secret"):
        verifier.validate_text()
