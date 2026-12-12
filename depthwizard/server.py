"""FastAPI app: serves the viewer, processed scenes, and the upload -> job -> scene API.

Endpoints
  GET  /api/health              liveness probe
  GET  /api/version             package version, default model, loaded model (if any)
  GET  /api/models              registered checkpoints
  GET  /api/scenes              processed scenes, newest first
  POST /api/jobs                multipart upload: image (+ reference, dem, gcps, gsd, osm_footprints) -> job
  GET  /api/jobs                recent jobs
  GET  /api/jobs/{id}           job state: queued | running | done | error
  GET  /api/geolibre/{scene}    open a scene in GeoLibre (COG layers on a web map)
  /scenes/...                   scene files;  /  the 3D viewer
Jobs run one at a time on a single worker thread (bounded memory); others wait in the queue.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_MB = float(os.environ.get("DEPTHWIZARD_MAX_UPLOAD_MB", 2048))
MAX_JOBS_KEPT = 200
ALLOWED = {"image": {".tif", ".tiff", ".png", ".jpg", ".jpeg"}, "reference": {".tif", ".tiff"},
           "dem": {".tif", ".tiff"}, "gcps": {".csv", ".txt"}}
SCENE_ID = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
GROUPS = (("bench_", "LiDAR benchmark (USGS 3DEP)"), ("gamus_", "GAMUS test tiles"),
          ("india_", "India demos"), ("sf_", "LiDAR reference only"))


def _save_upload(up: UploadFile, dest: Path, limit_bytes: int) -> None:
    """Stream an upload to disk, refusing it once it exceeds the size limit."""
    n = 0
    with open(dest, "wb") as fh:
        while chunk := up.file.read(1 << 20):
            n += len(chunk)
            if n > limit_bytes:
                raise HTTPException(413, f"{up.filename}: larger than {limit_bytes / 2**20:.0f} MB")
            fh.write(chunk)


def create_app(data_dir: str | os.PathLike) -> FastAPI:
    data_dir = Path(data_dir).resolve()
    scenes_dir, uploads_dir = data_dir / "scenes", data_dir / "uploads"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    jobs: OrderedDict[str, dict] = OrderedDict()
    jobs_lock = threading.Lock()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depthwizard-job")

    @asynccontextmanager
    async def lifespan(_app):
        yield
        worker.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="DepthWizard", version=__version__, lifespan=lifespan,
                  description="Single-view satellite/aerial image -> metric DSM -> interactive 3D digital twin")
    app.add_middleware(GZipMiddleware, minimum_size=4096, compresslevel=4)
    origins = [o for o in os.environ.get("DEPTHWIZARD_CORS_ORIGINS", "").split(",") if o]
    if origins:
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.middleware("http")
    async def no_cache_shell(request, call_next):
        # the page shell and scene manifests must never be stale; hashed assets can be cached
        resp = await call_next(request)
        path = request.url.path
        if path == "/" or path.endswith((".html", "scene.json")) or path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/version")
    def version():
        from . import pipeline
        from .weights import DEFAULT_MODEL
        loaded = pipeline._MODEL.info() if pipeline._MODEL is not None and hasattr(pipeline._MODEL, "info") else None
        return {"version": __version__, "default_model": os.environ.get("DEPTHWIZARD_WEIGHTS") or DEFAULT_MODEL,
                "loaded_model": loaded}

    @app.get("/api/models")
    def models():
        from .weights import REGISTRY
        return [dict(name=c.name, variant=c.variant, size_mb=c.size_mb, summary=c.summary, licence=c.licence)
                for c in REGISTRY.values()]

    @app.get("/api/scenes")
    def list_scenes():
        out = []
        for d in sorted((p for p in scenes_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
            f = d / "scene.json"
            if not f.exists():
                continue
            try:
                m = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            group = next((g for pre, g in GROUPS if d.name.startswith(pre)), "Your uploads")
            out.append(dict(id=d.name, url=f"./scenes/{d.name}", title=m.get("title") or d.name,
                            height_kind=m.get("height_kind"), group=group))
        return out

    def _run(jid: str, paths: dict, gsd: float | None, title: str, osm: bool):
        from .pipeline import process  # imported lazily: pulls in torch
        job = jobs[jid]
        job.update(state="running", message="Starting", started=time.time())
        out = scenes_dir / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', title)[:60]}-{jid}"
        try:
            rep = process(paths["image"], out, reference=paths.get("reference"), dem=paths.get("dem"),
                          gcps=paths.get("gcps"), gsd=gsd, title=title, osm_footprints=osm,
                          progress=lambda msg: job.update(message=msg))
            job.update(state="done", message="Done", scene_url=f"./scenes/{out.name}",
                       height_kind=rep.get("height_kind"), vs_reference=rep.get("vs_reference"))
        except Exception as e:  # report to the client; the traceback goes to the server log
            log.exception("job %s failed", jid)
            job.update(state="error", message=f"{type(e).__name__}: {e}")
        finally:
            job["finished"] = time.time()

    @app.post("/api/jobs")
    def create_job(image: UploadFile = File(...), reference: UploadFile | None = File(None),
                   dem: UploadFile | None = File(None), gcps: UploadFile | None = File(None),
                   gsd: float | None = Form(None), osm_footprints: bool = Form(False)):
        if gsd is not None and not (0.03 <= gsd <= 30):
            raise HTTPException(422, "gsd must be between 0.03 and 30 metres per pixel")
        jid = uuid.uuid4().hex[:10]
        jdir = uploads_dir / jid
        jdir.mkdir()
        paths = {}
        try:
            for key, up in (("image", image), ("reference", reference), ("dem", dem), ("gcps", gcps)):
                if up is None or not up.filename:
                    continue
                ext = Path(up.filename).suffix.lower()
                if ext not in ALLOWED[key]:
                    raise HTTPException(415, f"{key}: unsupported file type '{ext}' (allowed: {', '.join(sorted(ALLOWED[key]))})")
                p = jdir / f"{key}{ext}"
                _save_upload(up, p, int(MAX_UPLOAD_MB * 2**20))
                paths[key] = p
        except HTTPException:
            shutil.rmtree(jdir, ignore_errors=True)
            raise
        title = re.sub(r"[^\w .()-]+", "_", Path(image.filename or "upload").stem)[:80] or "upload"
        with jobs_lock:
            ahead = sum(j["state"] in ("queued", "running") for j in jobs.values())
            jobs[jid] = dict(id=jid, state="queued", title=title, created=time.time(),
                             message="Queued" if not ahead else f"Queued ({ahead} job(s) ahead)")
            while len(jobs) > MAX_JOBS_KEPT:
                jobs.popitem(last=False)
        worker.submit(_run, jid, paths, gsd, title, osm_footprints)
        return jobs[jid]

    @app.get("/api/jobs")
    def list_jobs():
        return list(reversed(jobs.values()))

    @app.get("/api/jobs/{jid}")
    def job_status(jid: str):
        if jid not in jobs:
            raise HTTPException(404, "unknown job")
        return jobs[jid]

    @app.get("/api/geolibre/{scene_id}", response_class=HTMLResponse)
    def geolibre_viewer(scene_id: str, request: Request):
        from .geolibre import page, project_for
        if not SCENE_ID.match(scene_id) or not (scenes_dir / scene_id / "scene.json").exists():
            raise HTTPException(404, "scene not found")
        return page(project_for(scenes_dir / scene_id, scene_id, str(request.base_url).rstrip("/")), scene_id)

    app.mount("/scenes", StaticFiles(directory=scenes_dir), name="scenes")
    if (STATIC / "index.html").exists():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="viewer")
    else:
        @app.get("/")
        def no_viewer():
            return JSONResponse({"error": "viewer not built: run `npm ci && npm run build` in web/"}, 503)

    return app
