"""Optional roof flattening with OpenStreetMap building footprints (experimental, off by default).

Each OSM building polygon that falls on the grid gets one height: the median predicted nDSM inside it. This
removes speckle on flat roofs but also erases real roof structure, and OSM coverage varies by country. It has not
been measured on the LiDAR benchmark, so it is opt-in (``--osm-footprints`` / API field ``osm_footprints``).
Data: (c) OpenStreetMap contributors, ODbL. Queried through the public Overpass API.
"""
from __future__ import annotations

import json
import os
import urllib.request

import numpy as np
from rasterio import features
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds, transform_geom

OVERPASS = os.environ.get("DEPTHWIZARD_OVERPASS_URL", "https://overpass-api.de/api/interpreter")
MIN_PIXELS = 20  # ignore footprints smaller than this on the grid (sheds, misaligned slivers)


def _query(bbox, timeout=60):
    s, w, n, e = bbox[1], bbox[0], bbox[3], bbox[2]
    q = (f'[out:json][timeout:{timeout}];(way["building"]({s},{w},{n},{e});'
         f'relation["building"]({s},{w},{n},{e}););out geom;')
    req = urllib.request.Request(OVERPASS, data=q.encode(), headers={"User-Agent": "depthwizard"})
    with urllib.request.urlopen(req, timeout=timeout + 15) as r:
        return json.loads(r.read())


def _polygons(data):
    for el in data.get("elements", []):
        rings = []
        if el.get("type") == "way" and el.get("geometry"):
            rings = [el["geometry"]]
        elif el.get("type") == "relation":
            rings = [m["geometry"] for m in el.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
        for ring in rings:
            if len(ring) >= 4:
                yield {"type": "Polygon", "coordinates": [[(p["lon"], p["lat"]) for p in ring]]}


def flatten_roofs(ndsm, transform, crs):
    """Return (ndsm with each OSM building set to its median height, info dict)."""
    h, w = ndsm.shape
    bbox = transform_bounds(crs, "EPSG:4326", *array_bounds(h, w, transform), densify_pts=21)
    polys = [transform_geom("EPSG:4326", crs, g) for g in _polygons(_query(bbox))]
    if not polys:
        return ndsm, dict(buildings=0, source="OpenStreetMap (ODbL)")
    ids = features.rasterize(((g, i + 1) for i, g in enumerate(polys)), out_shape=(h, w), transform=transform,
                             fill=0, dtype="int32", all_touched=False)
    out = ndsm.copy()
    flat = ids.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(1, len(polys) + 2))
    vals = ndsm.ravel()
    used = 0
    for k in range(len(polys)):
        px = order[bounds[k]:bounds[k + 1]]
        if px.size < MIN_PIXELS:
            continue
        med = np.nanmedian(vals[px])
        if np.isfinite(med):
            out.ravel()[px] = med
            used += 1
    return out, dict(buildings=used, polygons=len(polys), source="OpenStreetMap (ODbL)")
