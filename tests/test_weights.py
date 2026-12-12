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


def test_checkpoint_with_other_transformers_naming_loads(tmp_path):
    """Kaggle's newer transformers names DINOv2 attention weights q_proj/k_proj/v_proj/o_proj; older installs use
    attention.query/key/value and output.dense. A checkpoint saved under either scheme must load and predict the same."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from transformers import AutoConfig, AutoModelForDepthEstimation

    from depthwizard.model import _ATTN_RENAMES, CONFIGS, HeightModel

    torch.manual_seed(0)
    sd = AutoModelForDepthEstimation.from_config(AutoConfig.from_pretrained(CONFIGS / "Small")).state_dict()
    uses_old = any(a in k for k in sd for a, _ in _ATTN_RENAMES)

    def flip(k):
        for a, b in _ATTN_RENAMES:
            o, n = (a, b) if uses_old else (b, a)
            if o in k:
                return k.replace(o, n)
        return k

    other = {flip(k): v for k, v in sd.items()}
    assert len(set(other) - set(sd)) == 96  # 12 layers x 4 projections x (weight, bias)
    a, b = tmp_path / "this.pt", tmp_path / "other.pt"
    torch.save({"state_dict": sd, "meta": {"variant": "Small"}}, a)
    torch.save({"state_dict": other, "meta": {"variant": "Small"}}, b)
    img = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    pa, _ = HeightModel(str(a), threads=2).predict(img, n_tta=1)
    pb, _ = HeightModel(str(b), threads=2).predict(img, n_tta=1)
    assert np.array_equal(pa, pb)
