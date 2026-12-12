import numpy as np
import pytest

from depthwizard import model as M
from depthwizard import pipeline as P


class FakeNet(M.HeightModel):
    """Stands in for the network: 'height' = green channel / 10, so outputs are checkable."""

    def __init__(self):
        pass

    def _forward(self, batch):
        return batch[:, 1] * 25.5  # green in [0,1] -> 0..25.5 m


@pytest.fixture
def fake_model(monkeypatch):
    net = FakeNet()
    monkeypatch.setattr(P, "get_model", lambda progress=None: net)
    return net


@pytest.fixture
def png_bytes():
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.full((200, 300, 3), 128, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
