"""HTTP API: health, validation, and a full upload -> job -> scene round trip with a stub model."""
import time

import pytest
from fastapi.testclient import TestClient

from depthwizard import server
from depthwizard.server import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        yield c


def test_health_and_version(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    v = client.get("/api/version").json()
    assert v["version"] and v["default_model"]
    names = [m["name"] for m in client.get("/api/models").json()]
    assert "v3a-base" in names


def test_rejects_unsupported_type(client):
    r = client.post("/api/jobs", files={"image": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415


def test_rejects_bad_gsd(client, png_bytes):
    r = client.post("/api/jobs", files={"image": ("a.png", png_bytes, "image/png")}, data={"gsd": "500"})
    assert r.status_code == 422


def test_rejects_oversize(client, png_bytes, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_MB", 0.0001)
    r = client.post("/api/jobs", files={"image": ("a.png", png_bytes, "image/png")})
    assert r.status_code == 413


def test_upload_runs_job_and_lists_scene(client, png_bytes, fake_model):
    job = client.post("/api/jobs", files={"image": ("my tile.png", png_bytes, "image/png")}, data={"gsd": "0.66"}).json()
    assert job["state"] in ("queued", "running", "done")
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job["state"] == "done", job
    assert job["height_kind"] == "relative"
    scenes = client.get("/api/scenes").json()
    assert len(scenes) == 1 and scenes[0]["group"] == "Your uploads"
    meta = client.get(scenes[0]["url"].lstrip(".") + "/scene.json").json()
    assert meta["layers"]["dsm"]["stats"]["max"] == pytest.approx(12.8, abs=0.05)


def test_unknown_job_and_scene(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/geolibre/..%2Fetc").status_code == 404
