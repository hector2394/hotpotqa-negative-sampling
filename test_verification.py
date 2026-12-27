import hashlib
import json

import pytest

import verify


@pytest.mark.parametrize("name", ["PROTOCOL.md", "DEV-REVIEW.md"])
def test_document_revision_preserves_seal_and_checks_current_bytes(tmp_path, monkeypatch, name):
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    protocol = tmp_path / name
    protocol.write_bytes(b"edited protocol")
    revision = {
        "path": name,
        "sealed_sha256": hashlib.sha256(b"original protocol").hexdigest(),
        "current_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
    }
    (tmp_path / "documentation-revisions.json").write_text(json.dumps({name: revision}))
    verify.source_digest(name, revision["current_sha256"])
    verify.source_digest(name, revision["sealed_sha256"])
    with pytest.raises(ValueError, match="original document seal"):
        verify.source_digest(name, "wrong")
    protocol.write_bytes(b"unrecorded edit")
    with pytest.raises(ValueError, match=name):
        verify.source_digest(name, revision["sealed_sha256"])


def test_other_sources_still_require_the_exact_sealed_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    source = tmp_path / "net.py"
    source.write_bytes(b"original code")
    seal = hashlib.sha256(source.read_bytes()).hexdigest()
    verify.source_digest("net.py", seal)
    source.write_bytes(b"modified code")
    with pytest.raises(ValueError, match="net.py"):
        verify.source_digest("net.py", seal)
