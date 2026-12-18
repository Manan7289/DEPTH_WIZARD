"""DepthWizard command line.

  depthwizard [serve] [--data DIR] [--host H] [--port P] [--weights W]   viewer + upload API
  depthwizard process IMAGE -o OUT [--reference R] [--dem D] ...          image -> DSM GeoTIFFs + 3D scene
  depthwizard export-onnx [--weights W] -o model.onnx                     ONNX export for torch-free serving
  depthwizard weights list | download NAME                                checkpoint registry
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import webbrowser

from . import __version__


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _weights(spec: str | None) -> None:
    if spec:
        os.environ["DEPTHWIZARD_WEIGHTS"] = os.path.abspath(spec) if os.path.exists(spec) else spec


def cmd_serve(a) -> None:
    _weights(a.weights)
    import uvicorn

    from .server import create_app
    app = create_app(a.data)
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{a.host}:{a.port}/")).start()
    logging.getLogger("depthwizard").info("DepthWizard %s at http://%s:%s/ (data: %s)", __version__, a.host, a.port,
                                          os.path.abspath(a.data))
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


def cmd_process(a) -> None:
    _weights(a.weights)
    from .pipeline import process
    rep = process(a.image, a.out, reference=a.reference, dem=a.dem, gcps=a.gcps, gsd=a.gsd, n_tta=a.tta,
                  osm_footprints=a.osm_footprints, progress=lambda m: print("  " + m, file=sys.stderr))
    print(json.dumps(rep, indent=1))


def cmd_export_onnx(a) -> None:
    from .model import export_onnx
    from .weights import resolve
    out = export_onnx(str(resolve(a.weights)[0]), a.out, opset=a.opset)
    print(out)


def cmd_weights(a) -> None:
    from .weights import DEFAULT_MODEL, REGISTRY, resolve_one
    if a.action == "list":
        for c in REGISTRY.values():
            star = "*" if c.name == DEFAULT_MODEL else " "
            print(f"{star} {c.name:10s} {c.variant:5s} {c.size_mb:4d} MB  {c.summary}  [{c.licence}]")
    else:
        print(resolve_one(a.name, progress=lambda m: print("  " + m, file=sys.stderr)))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="depthwizard", description="Single-view satellite image -> DSM -> 3D flythrough")
    ap.add_argument("--version", action="version", version=f"depthwizard {__version__}")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    s = sub.add_parser("serve", help="start the viewer and upload API")
    s.add_argument("--data", default=os.environ.get("DEPTHWIZARD_DATA", "depthwizard_data"),
                   help="folder for uploads and processed scenes")
    s.add_argument("--host", default=os.environ.get("DEPTHWIZARD_HOST", "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(os.environ.get("DEPTHWIZARD_PORT", "8000")))
    s.add_argument("--no-browser", action="store_true")
    s.add_argument("--weights", help="checkpoint path(s) or registered name (default: v12-base)")
    s.set_defaults(fn=cmd_serve)

    p = sub.add_parser("process", help="image -> DSM GeoTIFFs + 3D scene, no UI")
    p.add_argument("image")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--reference", help="reference DSM GeoTIFF to score against")
    p.add_argument("--dem", help="terrain DEM to use instead of FABDEM (offline use)")
    p.add_argument("--gcps", help="CSV of ground control points x,y,z in the image CRS")
    p.add_argument("--gsd", type=float, help="pixel size in metres for PNG/JPG")
    p.add_argument("--tta", type=int, help="test-time augmentation variants (1-8)")
    p.add_argument("--osm-footprints", action="store_true", help="experimental: flatten roofs with OSM buildings")
    p.add_argument("--weights")
    p.set_defaults(fn=cmd_process)

    e = sub.add_parser("export-onnx", help="export a checkpoint to ONNX")
    e.add_argument("--weights", default=None)
    e.add_argument("-o", "--out", required=True)
    e.add_argument("--opset", type=int, default=17)
    e.set_defaults(fn=cmd_export_onnx)

    w = sub.add_parser("weights", help="list or download registered checkpoints")
    w.add_argument("action", choices=["list", "download"])
    w.add_argument("name", nargs="?", default=None)
    w.set_defaults(fn=cmd_weights)
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"serve", "process", "export-onnx", "weights"}
    if not any(t in commands for t in argv) and not (argv and argv[0] in ("-h", "--help", "--version")):
        i = 0  # backwards compatible: `depthwizard --data runs --weights x.pt` means `serve`
        while i < len(argv) and argv[i] in ("-v", "--verbose"):
            i += 1
        argv.insert(i, "serve")
    a = build_parser().parse_args(argv)
    _setup_logging(a.verbose)
    if a.cmd == "weights" and a.action == "download" and not a.name:
        build_parser().error("weights download needs a NAME")
    a.fn(a)


if __name__ == "__main__":
    main()
