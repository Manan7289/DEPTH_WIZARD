"""ONNX export + ONNX Runtime backend must reproduce the PyTorch backend (random-weight Small model, no download)."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")


def test_onnx_matches_torch(tmp_path):
    from transformers import AutoConfig, AutoModelForDepthEstimation

    from depthwizard.model import CONFIGS, HeightModel, export_onnx

    torch.manual_seed(0)
    net = AutoModelForDepthEstimation.from_config(AutoConfig.from_pretrained(CONFIGS / "Small"))
    ck = tmp_path / "rand.pt"
    torch.save({"state_dict": net.state_dict(), "meta": {"variant": "Small", "in_size": 518, "run": "random"}}, ck)
    onnx_path = export_onnx(str(ck), tmp_path / "rand.onnx")
    img = np.random.default_rng(0).integers(0, 255, (300, 260, 3), dtype=np.uint8)
    a, _ = HeightModel(str(ck), threads=2).predict(img, n_tta=1)
    m = HeightModel(str(onnx_path), threads=2)
    b, _ = m.predict(img, n_tta=1)
    assert m.info()["backend"] == "onnx" and a.shape == b.shape == img.shape[:2]
    scale = max(1e-3, float(np.abs(a).mean()))
    assert float(np.abs(a - b).mean()) / scale < 0.02
