import hashlib

import pytest

from depthwizard import weights as W


def test_local_path_resolves(tmp_path):
    p = tmp_path / "m.pt"
    p.write_bytes(b"x")
    assert W.resolve(str(p)) == [p.resolve()]


def test_missing_path_and_unknown_name():
    with pytest.raises(W.WeightsError):
        W.resolve_one("does/not/exist.pt")
    with pytest.raises(W.WeightsError):
        W.resolve_one("no-such-model")


def test_registry_entries_are_well_formed():
    for c in W.REGISTRY.values():
        assert len(c.sha256) == 64 and c.file.endswith(".pt") and c.variant in ("Small", "Base", "Large")
    assert W.DEFAULT_MODEL in W.REGISTRY


def test_download_rejects_checksum_mismatch(tmp_path, monkeypatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"not the real weights")
    with pytest.raises(W.WeightsError, match="checksum mismatch"):
        W._download(src.as_uri(), tmp_path / "out.pt", "0" * 64, None)
    assert not (tmp_path / "out.pt").exists()
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    assert W._download(src.as_uri(), tmp_path / "ok.pt", good, None).read_bytes() == src.read_bytes()
