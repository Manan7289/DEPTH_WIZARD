"""Model checkpoint registry: named, checksummed releases with download-on-first-use.

A weights spec is either a path to a local ``.pt`` file, a comma-separated list of paths/names (an ensemble),
or a registered name such as ``v3a-base``. Named checkpoints are looked up in ``./weights`` and the user cache
(``~/.cache/depthwizard``) and otherwise downloaded from ``DEPTHWIZARD_RELEASE_URL``. Every download is
verified against the SHA-256 recorded here before it is used.
"""
from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

RELEASE_URL = os.environ.get(
    "DEPTHWIZARD_RELEASE_URL", "https://github.com/Manan7289/DEPTH_WIZARD/releases/download/weights-v2"
)
CACHE_DIR = Path(os.environ.get("DEPTHWIZARD_CACHE", Path.home() / ".cache" / "depthwizard"))
REPO_WEIGHTS = Path(__file__).resolve().parent.parent / "weights"


@dataclass(frozen=True)
class Checkpoint:
    name: str
    file: str
    sha256: str
    variant: str
    size_mb: int
    summary: str
    licence: str


# Numbers are the held-out GAMUS test split (2,861 tiles), one view per tile; see docs/MODEL_CARD.md for every test set.
REGISTRY: dict[str, Checkpoint] = {
    c.name: c
    for c in (
        Checkpoint("v12-base", "v12_base.pt", "25791976f7e27710a6d9fe31a0c237b5a2d5c6487b0ec5fb5be77696272b91b2",
                   "Base", 195, "GAMUS test RMSE 3.54 m, MAE 1.54 m, r 0.880; best on every held-out tile set; "
                   "runs at 1036 px, about 2.4x slower than v10-base on CPU",
                   "CC-BY-NC-4.0 (Depth Anything V2 Base backbone)"),
        Checkpoint("v10-base", "v10_base.pt", "41d0b6db9b96c6c015c3b6396568535bc2c9ff0f31b0bb7eff7ab000f4eccee1",
                   "Base", 195, "GAMUS test RMSE 3.66 m, MAE 1.64 m, r 0.871; best at the normal 518 px input",
                   "CC-BY-NC-4.0 (Depth Anything V2 Base backbone)"),
        Checkpoint("v9-base", "v9_base.pt", "ea22e473d5d5ec0f6e4c3dcf75aa0b78e343725b80214d6b12e844abbb03e022",
                   "Base", 195, "GAMUS test RMSE 3.69 m, MAE 1.64 m, r 0.868; previous default",
                   "CC-BY-NC-4.0 (Depth Anything V2 Base backbone)"),
        Checkpoint("v8-base", "v8_base.pt", "c719143d8132e5f991ec819c3fb852de71548f0721b6a96db7ee69c5cad0cd4e",
                   "Base", 195, "GAMUS test RMSE 3.78 m, MAE 1.71 m; best on the US LiDAR benchmark (forest sites)",
                   "CC-BY-NC-4.0 (Depth Anything V2 Base backbone)"),
        Checkpoint("v3a-base", "v3a_base.pt", "9a9d1918f55669f84feff463364105be8ee989446deab2afd318f72cc93e67d0",
                   "Base", 195, "GAMUS test RMSE 3.76 m, MAE 1.68 m, r 0.864",
                   "CC-BY-NC-4.0 (Depth Anything V2 Base backbone)"),
        Checkpoint("v5-small", "v5_small.pt", "8953eece795d57b1af3aff1815a1001a860fd554151358d754747bbe7f91f7d5",
                   "Small", 50, "GAMUS test RMSE 3.95 m, MAE 1.77 m, r 0.848; best on rural NAIP and France/Switzerland",
                   "Apache-2.0 (Depth Anything V2 Small backbone)"),
        Checkpoint("v3a-small", "v3a_small.pt", "b556c114c57854f51a56d7ce463276abdfe3af1dbee89941d710970c9a71f12b",
                   "Small", 50, "about 4x faster than Base on CPU", "Apache-2.0 (Depth Anything V2 Small backbone)"),
    )
}
DEFAULT_MODEL = os.environ.get("DEPTHWIZARD_MODEL", "v12-base")


class WeightsError(RuntimeError):
    """A checkpoint could not be found, downloaded or verified."""


def sha256_of(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, expected_sha: str, progress: Callable[[str], None] | None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            total, done = int(r.headers.get("Content-Length") or 0), 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(f"Downloading model weights: {done / total:.0%} of {total / 1e6:.0f} MB")
    except Exception as e:  # network errors, 404 before a release is published, ...
        tmp.unlink(missing_ok=True)
        raise WeightsError(f"download of {url} failed: {type(e).__name__}: {e}") from e
    got = sha256_of(tmp)
    if got != expected_sha:
        tmp.unlink(missing_ok=True)
        raise WeightsError(f"checksum mismatch for {url}: expected {expected_sha}, got {got}")
    os.replace(tmp, dest)
    return dest


def resolve_one(spec: str, progress: Callable[[str], None] | None = None) -> Path:
    """Return a local path for one weights spec (path or registered name)."""
    p = Path(spec).expanduser()
    if p.suffix in (".pt", ".onnx") or p.exists():
        if not p.exists():
            raise WeightsError(f"weights file not found: {p}")
        return p.resolve()
    ck = REGISTRY.get(spec)
    if ck is None:
        raise WeightsError(f"unknown model '{spec}'; known: {', '.join(REGISTRY)} (or pass a path to a .pt file)")
    for cand in (REPO_WEIGHTS / ck.file, CACHE_DIR / ck.file):
        if cand.exists():
            return cand
    return _download(f"{RELEASE_URL}/{ck.file}", CACHE_DIR / ck.file, ck.sha256, progress)


def resolve(spec: str | None = None, progress: Callable[[str], None] | None = None) -> list[Path]:
    """Resolve a (possibly comma-separated) weights spec. Default: $DEPTHWIZARD_WEIGHTS, then the default model."""
    spec = spec or os.environ.get("DEPTHWIZARD_WEIGHTS") or DEFAULT_MODEL
    return [resolve_one(s.strip(), progress) for s in str(spec).split(",") if s.strip()]
