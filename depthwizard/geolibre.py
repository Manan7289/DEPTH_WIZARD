"""Open a processed scene in GeoLibre (web.geolibre.app) as cloud-optimised GeoTIFF layers on a 2D/2.5D map.

The scene's GeoTIFFs are converted to COGs on first request and served from /scenes; the returned page embeds the
GeoLibre web app and hands it a project with those layers. Only georeferenced scenes have a map position.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import rasterio
from rasterio.shutil import copy as rio_copy
from rasterio.warp import transform_bounds

LAYERS = (  # (file stem, layer name, colormap, visible)
    ("dsm", "Predicted DSM (m)", "terrain", True),
    ("ndsm", "Above-ground height nDSM (m)", "viridis", False),
    ("ref", "Reference DSM (m)", "terrain", False),
    ("conf", "Uncertainty (+/- m)", "magma", False),
)
GEOLIBRE = "https://web.geolibre.app"


def ensure_cogs(scene_dir: Path) -> list[str]:
    made = []
    for stem, *_ in LAYERS:
        src, dst = scene_dir / f"{stem}.tif", scene_dir / f"{stem}_cog.tif"
        if src.exists() and not dst.exists():
            rio_copy(src, dst, driver="COG", compress="DEFLATE", predictor=3, overview_resampling="average")
        if dst.exists():
            made.append(dst.name)
    return made


def project_for(scene_dir: Path, scene_id: str, base_url: str) -> dict:
    ensure_cogs(scene_dir)
    center = [0.0, 0.0]
    dsm = scene_dir / "dsm_cog.tif"
    if dsm.exists():
        with rasterio.open(dsm) as s:
            if s.crs is not None:
                b = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
                center = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
    layers = []
    for stem, name, cmap, visible in LAYERS:
        if not (scene_dir / f"{stem}_cog.tif").exists():
            continue
        url = f"{base_url}/scenes/{scene_id}/{stem}_cog.tif"
        layers.append({"id": f"{stem}-cog", "name": name, "type": "cog", "visible": visible, "opacity": 0.9,
                       "metadata": {"customLayerType": "raster", "rasterSource": "url",
                                    "rasterState": {"colormap": cmap}, "sourceKind": "maplibre-gl-raster"},
                       "source": {"type": "raster", "url": url}, "sourcePath": url})
    return {"version": "0.1.0", "name": f"DepthWizard - {scene_id}",
            "mapView": {"center": center, "zoom": 15, "bearing": 0, "pitch": 45},
            "basemapStyleUrl": "https://tiles.openfreemap.org/styles/dark", "basemapVisible": True, "basemapOpacity": 1,
            "layers": layers,
            "plugins": {"activePluginIds": ["maplibre-layer-control", "maplibre-deckgl-viz"]}}


def page(project: dict, scene_id: str) -> str:
    proj = json.dumps(project).replace("</", "<\\/")
    title = html.escape(scene_id)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><title>DepthWizard GeoLibre - {title}</title>
<style>html,body{{margin:0;height:100%;background:#111}}#frame{{border:0;width:100%;height:100vh;display:block}}
#loading{{position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);color:#fff;font:1.1rem sans-serif}}</style>
</head><body><div id="loading">Loading GeoLibre...</div>
<iframe id="frame" src="{GEOLIBRE}/?embed=1" allow="fullscreen"></iframe>
<script type="application/json" id="proj">{proj}</script>
<script>
const frame = document.getElementById("frame"), proj = JSON.parse(document.getElementById("proj").textContent);
window.addEventListener("message", (e) => {{
  if (e.source !== frame.contentWindow || e.origin !== "{GEOLIBRE}") return;
  if (e.data && e.data.type === "geolibre:ready") {{
    frame.contentWindow.postMessage({{type: "geolibre:load-project", project: proj, seq: 1}}, "{GEOLIBRE}");
    document.getElementById("loading")?.remove();
  }}
}});
</script></body></html>"""
