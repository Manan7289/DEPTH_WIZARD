# New Zealand training tiles from LINZ open data, in our training format
# (512x512 at 0.66 m/px RGB + above-ground height in metres).
#
#   Labels : LINZ LiDAR 1 m DSM (first return) minus LiDAR 1 m DEM (bare earth), NZVD2016 metres.
#   Imagery: LINZ urban aerial photos (0.075 m), same city and same year as the LiDAR flight.
#   Both are cloud-optimised GeoTIFFs in NZTM2000 (EPSG:2193) on anonymous public S3 buckets
#   (s3://nz-elevation, s3://nz-imagery), licence CC BY 4.0 ("Sourced from LINZ, CC BY 4.0").
#
# Why: tall buildings are the largest remaining error source and GAMUS has almost none. Auckland, Wellington and
# Christchurch CBDs add 50-200 m towers with pixel-aligned labels. Each city gets a share of windows inside its CBD
# and the rest spread over the urban area.
#
# Checks (handover rules): heights are metres (no feet conversion needed, verified on the tallest towers below);
# the DEM is interpolated under buildings, so DSM - DEM keeps roofs (unlike Dutch AHN); windows with >10 % nodata,
# missing imagery, or non-zero ground level are dropped; splits are by 2 km block so neighbours never straddle splits.
import hashlib, json, math, os, random, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tiff,.tif")
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from rasterio.warp import transform as warp_transform

OUT = os.environ.get("LINZ_OUT", "/kaggle/working")
S, GSD = 512, 0.66
SPAN = S * GSD
SCALE = float(os.environ.get("LINZ_SCALE", 1.0))      # multiply every city's tile count (smoke runs: 0.01)
MAX_MIN = float(os.environ.get("LINZ_MAX_MIN", 200))   # wall-clock budget in minutes
WORKERS = int(os.environ.get("LINZ_WORKERS", 16))
T0 = time.time(); random.seed(0); np.random.seed(0)
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)

ELEV = "https://nz-elevation.s3.ap-southeast-2.amazonaws.com"
IMG = "https://nz-imagery.s3.ap-southeast-2.amazonaws.com"
# (city code, LiDAR surveys, imagery survey, CBD lon/lat, CBD radius m, tiles total, CBD share)
CITIES = [
    ("AKL", ["auckland/auckland-part-1_2024", "auckland/auckland-part-2_2024"], "auckland/auckland_2024_0.075m",
     (174.7650, -36.8480), 1600, 1200, 0.45),
    ("WLG", ["wellington/wellington-city_2025"], "wellington/wellington_2025_0.075m", (174.7760, -41.2865), 1300, 600, 0.45),
    ("CHC", ["canterbury/christchurch-and-ashley-river_2018-2019"], "canterbury/christchurch_2018-2019_0.075m",
     (172.6365, -43.5320), 1500, 500, 0.35),
]

def fetch(url, timeout=60, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))

def list_keys(base, prefix):
    """All object keys under prefix (S3 ListObjectsV2, anonymous)."""
    keys, token = [], None
    while True:
        u = f"{base}/?list-type=2&max-keys=1000&prefix={prefix}" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
        x = fetch(u).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)

def _item_bounds(base, key):
    """Exact NZTM bounds of one tile from its STAC item geometry (the tile is an NZTM rectangle)."""
    g = json.loads(fetch(f"{base}/{key}.json"))["geometry"]["coordinates"][0]
    xs, ys = warp_transform("EPSG:4326", "EPSG:2193", [p[0] for p in g], [p[1] for p in g])
    return tuple(float(round(v)) for v in (min(xs), min(ys), max(xs), max(ys)))

def _row_col(name):  # SHEET_SCALE_RRCC (or RRRCCC at 1:500) -> 1-based row, col within the 1:50k sheet
    idx = name.split("_")[2]; h = len(idx) // 2
    return int(idx[:h]), int(idx[h:])

def tile_index(base, prefix):
    """{tile name: (url, (xmin, ymin, xmax, ymax) in NZTM)}.
    LINZ tiles sit on a regular grid inside each 1:50k map sheet (name SHEET_SCALE_ROWCOL), so one STAC item per
    (sheet, scale) gives the sheet origin and every other tile follows from its name. A second item per group is
    checked against the prediction; groups that disagree fall back to reading every item."""
    keys = [k[:-5] for k in list_keys(base, prefix) if k.endswith(".tiff")]
    groups = {}
    for k in keys:
        n = k.rsplit("/", 1)[-1]
        groups.setdefault(tuple(n.split("_")[:2]), []).append(k)
    out = {}
    def solve(item):
        (sheet, scale), ks = item
        try:
            b = _item_bounds(base, ks[0]); w, h = b[2] - b[0], b[3] - b[1]
            r0, c0 = _row_col(ks[0].rsplit("/", 1)[-1])
            left, top = b[0] - (c0 - 1) * w, b[3] + (r0 - 1) * h
            pred = lambda k: (lambda r, c: (left + (c - 1) * w, top - r * h, left + c * w, top - (r - 1) * h))(*_row_col(k.rsplit("/", 1)[-1]))
            if len(ks) > 1 and max(abs(a - b_) for a, b_ in zip(pred(ks[-1]), _item_bounds(base, ks[-1]))) > 2:
                return {k.rsplit("/", 1)[-1]: (f"{base}/{k}.tiff", _item_bounds(base, k)) for k in ks}
            return {k.rsplit("/", 1)[-1]: (f"{base}/{k}.tiff", pred(k)) for k in ks}
        except Exception as e:
            log("index error", sheet, scale, repr(e)[:120]); return {}
    with ThreadPoolExecutor(16) as ex:
        for d in ex.map(solve, groups.items()):
            out.update(d)
    return out

def inside(win, box, margin=2.0):
    return box[0] + margin <= win[0] and box[1] + margin <= win[1] and win[2] <= box[2] - margin and win[3] <= box[3] - margin

def overlaps(win, box):
    return win[0] < box[2] and win[2] > box[0] and win[1] < box[3] and win[3] > box[1]

def read_grid(url, win, bands, resampling):
    """Read an NZTM window from a COG onto the 512x512 0.66 m grid (uses COG overviews when downsampling)."""
    with rasterio.open(url) as ds:
        w = from_bounds(*win, ds.transform)
        a = ds.read(bands, window=w, out_shape=(len(bands), S, S), resampling=resampling, boundless=True,
                    fill_value=ds.nodata if ds.nodata is not None else 0, masked=True)
    return a

def make_tile(city, dsm_idx, img_idx, cx, cy):
    """One training window centred on (cx, cy) NZTM. Returns (rgb, agl, meta) or ("skip", reason)."""
    win = (cx - SPAN / 2, cy - SPAN / 2, cx + SPAN / 2, cy + SPAN / 2)
    dsm = next((v for v in dsm_idx.values() if inside(win, v[1])), None)
    if dsm is None:
        return ("skip", "no_lidar")
    imgs = [v for v in img_idx.values() if overlaps(win, v[1])]
    if not imgs:
        return ("skip", "no_imagery")
    try:
        hs = read_grid(dsm[0], win, [1], Resampling.bilinear)[0]
        hg = read_grid(dsm[0].replace("/dsm_1m/", "/dem_1m/"), win, [1], Resampling.bilinear)[0]
        h = (hs.astype(np.float32) - hg.astype(np.float32)).filled(np.nan)
        if np.isfinite(h).mean() < 0.9:
            return ("skip", "lidar_nodata")
        rgb = np.zeros((3, S, S), np.float32); cov = np.zeros((S, S), np.float32)
        for url, box in imgs:  # imagery tiles are 480x720 m; a window touches up to four of them
            ib = (max(win[0], box[0]), max(win[1], box[1]), min(win[2], box[2]), min(win[3], box[3]))
            c0 = int(round((ib[0] - win[0]) / GSD)); c1 = int(round((ib[2] - win[0]) / GSD))
            r0 = int(round((win[3] - ib[3]) / GSD)); r1 = int(round((win[3] - ib[1]) / GSD))
            if c1 - c0 < 2 or r1 - r0 < 2:
                continue
            with rasterio.open(url) as ds:
                a = ds.read([1, 2, 3], window=from_bounds(*ib, ds.transform), out_shape=(3, r1 - r0, c1 - c0),
                            resampling=Resampling.average, boundless=True, fill_value=0)
                m = ds.read_masks(1, window=from_bounds(*ib, ds.transform), out_shape=(r1 - r0, c1 - c0), boundless=True) > 0
            m &= a.max(0) > 0
            rgb[:, r0:r1, c0:c1] = np.where(m, a, rgb[:, r0:r1, c0:c1]); cov[r0:r1, c0:c1] = np.maximum(cov[r0:r1, c0:c1], m)
        if cov.mean() < 0.98:
            return ("skip", "imagery_gap")
    except Exception as e:
        return ("err", repr(e)[:200])
    fin = h[np.isfinite(h)]
    if np.percentile(fin, 2) > 1.5:  # some ground must be visible
        return ("skip", "no_ground")
    if fin.max() > 400:  # nothing in NZ is taller than ~330 m (Sky Tower 328 m): a label error
        return ("skip", "too_tall")
    return (np.moveaxis(rgb.clip(0, 255).astype(np.uint8), 0, -1), h.astype(np.float32),
            dict(city=city, x=round(cx), y=round(cy), p99=float(np.percentile(fin, 99)), hmax=float(fin.max()),
                 survey=dsm[0].split("/")[4]))

REASONS = {}

def city_tiles(code, lidars, imagery, cbd, radius, n_total, cbd_share):
    n_total = max(2, int(round(n_total * SCALE)))
    dsm_idx = {}
    for lidar in lidars:  # several surveys may tile one city; the DEM sits next to each DSM tile
        dsm_idx.update({f"{lidar}/{k}": v for k, v in tile_index(ELEV, f"{lidar}/dsm_1m/2193/").items()})
    img_idx = tile_index(IMG, f"{imagery}/rgb/2193/")
    log(code, lidars, "dsm tiles", len(dsm_idx), "imagery tiles", len(img_idx))
    if not dsm_idx or not img_idx:
        return []
    (cx0,), (cy0,) = warp_transform("EPSG:4326", "EPSG:2193", [cbd[0]], [cbd[1]])
    img_boxes = list(img_idx.values())
    def candidate(is_cbd):
        if is_cbd:
            r, t = radius * math.sqrt(random.random()), random.uniform(0, 2 * math.pi)
            return cx0 + r * math.cos(t), cy0 + r * math.sin(t)
        b = random.choice(img_boxes)[1]  # uniform over imagery tiles -> follows the urban footprint
        return random.uniform(b[0], b[2]), random.uniform(b[1], b[3])
    got, n_cbd_want = [], int(n_total * cbd_share)
    for want, is_cbd in ((n_cbd_want, True), (n_total - n_cbd_want, False)):
        kept, tried, errs = 0, 0, 0
        with ThreadPoolExecutor(WORKERS) as ex:
            while kept < want and tried < want * 8 and (time.time() - T0) / 60 < MAX_MIN:
                cands = [candidate(is_cbd) for _ in range(WORKERS * 2)]
                for r in ex.map(lambda c: make_tile(code, dsm_idx, img_idx, *c), cands):
                    tried += 1
                    if isinstance(r[0], str):  # ("skip", reason) or ("err", message)
                        key = f"{code}:{r[1] if r[0] == 'skip' else 'read_error'}"
                        REASONS[key] = REASONS.get(key, 0) + 1
                        if r[0] == "err":
                            errs += 1
                            if errs <= 3:
                                log(code, "read error", r[1])
                        continue
                    if kept < want:
                        r[2]["cbd"] = is_cbd
                        got.append(r); kept += 1
                log(code, "cbd" if is_cbd else "urban", kept, "/", want, f"({tried} tried, {errs} errors)",
                    {k: v for k, v in REASONS.items() if k.startswith(code)})
    return got

tiles, stats = [], {}
for spec in CITIES:
    t = city_tiles(*spec); tiles += t
    stats.setdefault(spec[0], 0); stats[spec[0]] += len(t)
    if (time.time() - T0) / 60 > MAX_MIN:
        log("time budget reached"); break

n = len(tiles)
X = np.lib.format.open_memmap(f"{OUT}/linz_rgb.npy", "w+", np.uint8, (n, S, S, 3))
Y = np.lib.format.open_memmap(f"{OUT}/linz_agl.npy", "w+", np.float16, (n, S, S))
for i, (a, b, _) in enumerate(tiles):
    X[i] = a; Y[i] = np.clip(b, -5, 400)
X.flush(); Y.flush()
def block(m):  # 2 km blocks: neighbouring windows (338 m) stay in the same split
    return f"{m['city']}_{m['x'] // 2000}_{m['y'] // 2000}"
def stable_split(key):  # hash of the region id: a region keeps its split when a rebuild finds other regions
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"
split = [stable_split(block(t[2])) for t in tiles]
# Windows are 338 m wide and CBDs are sampled densely, so a val/test window near a block edge can share pixels with
# a window from another split. Mark those "excluded" (train.py ignores every label except train/val/test).
xy = np.array([[t[2]["x"], t[2]["y"]] for t in tiles], float).reshape(-1, 2); lab = np.array(split)
for i in np.flatnonzero(lab != "train"):
    if ((np.abs(xy[:, 0] - xy[i, 0]) < SPAN) & (np.abs(xy[:, 1] - xy[i, 1]) < SPAN) & (lab != lab[i])).any():
        split[i] = "excluded"
agl = np.nan_to_num(np.asarray(Y, np.float32))
tallest = sorted(({"city": t[2]["city"], "x": t[2]["x"], "y": t[2]["y"], "hmax": round(t[2]["hmax"], 1)} for t in tiles),
                 key=lambda d: -d["hmax"])[:10]
json.dump(dict(n=n, gsd=GSD, size=S, split=split, tiles=[t[2] for t in tiles], stats=stats,
               split_counts={k: split.count(k) for k in ("train", "val", "test", "excluded")},
               frac_px_over_20m=float((agl > 20).mean()) if n else 0.0, agl_mean=float(agl.mean()) if n else 0.0,
               tallest=tallest, rejected=REASONS, source="LINZ LiDAR DSM/DEM 1 m + LINZ urban aerial photos, CC BY 4.0",
               runtime_min=(time.time() - T0) / 60), open(f"{OUT}/linz_meta.json", "w"), indent=1)
log("tallest windows (sanity check vs known towers):", tallest[:5])
if n:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    top = list(np.argsort([-t[2]["p99"] for t in tiles])[:4]); sel = (top + list(np.random.choice(n, min(4, n), replace=False)))[:8]
    fig, ax = plt.subplots(4, 4, figsize=(16, 16))
    for k, i in enumerate(sel):
        r, c = divmod(k, 2)
        ax[r, 2 * c].imshow(X[i]); ax[r, 2 * c].set_title(json.dumps({k_: tiles[i][2][k_] for k_ in ("city", "x", "y")}))
        ax[r, 2 * c + 1].imshow(agl[i], vmin=0, vmax=60); ax[r, 2 * c + 1].set_title(f"height above ground, max {tiles[i][2]['hmax']:.0f} m")
    for a_ in ax.ravel(): a_.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/linz_montage.png", dpi=50)
log("DONE", n, "tiles", stats)
