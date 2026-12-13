# GENERATED from kaggle/naip_urban/naip_urban.py with URBAN_EXTRA=1 (builds the urban2 set); edit that file instead.
import os; os.environ['URBAN_EXTRA'] = '1'
# Build an extra training set of US DOWNTOWN tiles (tall buildings) — adapted from naip_prep.py;
# ground under towers comes from FABDEM where the LiDAR DTM keeps building remnants.
# (original header:) Build an extra training set of rural / forest / hilly / arid tiles: NAIP RGB (0.6 m) + USGS 3DEP LiDAR
# (DSM - DTM, 2 m) from Microsoft Planetary Computer, resampled to the GAMUS training format
# (512 x 512 tiles at 0.66 m/px, above-ground height in metres). Purpose: GAMUS covers only three
# eastern US cities; the model over-predicts rural vegetation height (measured on our benchmark).
#
# Integrity rules:
#  - LiDAR tiles within 0.5 deg of any benchmark site are never used (the benchmark stays held out)
#  - split by LiDAR tile (not by image tile): whole regions are train, val or test
#  - quality checks drop broken catalogue entries (LiDAR DTM far from FABDEM, DSM-DTM inconsistent)
import os, json, time, random, math, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio
from rasterio.warp import transform_bounds, reproject, Resampling

for k, v in (("GDAL_HTTP_TIMEOUT", "60"), ("GDAL_HTTP_MAX_RETRY", "4"), ("GDAL_HTTP_RETRY_DELAY", "2"),
             ("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"), ("VSI_CACHE", "TRUE")):
    os.environ.setdefault(k, v)
OUT = os.environ.get("URBAN_OUT", "/kaggle/working"); T0 = time.time(); S = 512; GSD = 0.66
N_ITEMS, TILES_PER_ITEM = int(os.environ.get("NAIP_ITEMS", 90)), int(os.environ.get("NAIP_TILES", 14))
BENCH = [(-122.400, 37.790), (-80.005, 40.444), (-104.993, 39.746), (-97.185, 38.154), (-96.935, 40.884),
         (-98.275, 29.264), (-105.275, 39.979), (-105.525, 39.824), (-83.165, 37.414), (-83.510, 35.604),
         (-77.555, 41.324), (-72.715, 43.894), (-119.915, 39.034)]
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
random.seed(0); np.random.seed(0)
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)

def _retry(fn, tries=8):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            if k == tries - 1:
                raise
            # 429 Too Many Requests: back off for real (the urban2 build died after three 2-6 s retries)
            time.sleep(min(90, 10 * 2 ** k) if getattr(e, "code", None) == 429 else 2 * (k + 1))

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return _retry(lambda: json.load(urllib.request.urlopen(req, timeout=120)))  # the STAC API returns the odd 502
def get(url): return _retry(lambda: json.load(urllib.request.urlopen(url, timeout=120)))
_tok = {}
def sign(href):
    c = "naip" if "/naip/" in href else ("3dep-lidar-dsm" if "-dsm/" in href else ("3dep-lidar-dtm" if "-dtm/" in href else "3dep-lidar-hag"))
    now = time.time()
    if c not in _tok or now - _tok[c][1] > 2400:
        _tok[c] = (get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{c}")["token"], now)
    return f"{href}?{_tok[c][0]}"

def near_bench(bb):
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    return any(abs(cx - x) < 0.5 + (bb[2] - bb[0]) / 2 and abs(cy - y) < 0.5 + (bb[3] - bb[1]) / 2 for x, y in BENCH)

FAB = "/vsicurl/https://huggingface.co/buckets/links-ads/fabdem/resolve/tiles/{g}/{t}_FABDEM_V1-2.tif"
def ns(v): return f"{'N' if v >= 0 else 'S'}{abs(v):02d}"
def ew(v): return f"{'E' if v >= 0 else 'W'}{abs(v):03d}"
def fabdem_url(lat, lon):
    la, lo = math.floor(lat / 10) * 10, math.floor(lon / 10) * 10
    return FAB.format(g=f"{ns(la)}{ew(lo)}-{ns(la + 10)}{ew(lo + 10)}_FABDEM_V1-2", t=f"{ns(lat)}{ew(lon)}")


CITIES = {  # downtown centres with USGS 3DEP coverage on Planetary Computer (re-probed 2026-12-12)
    "houston": (-95.366, 29.758), "dallas": (-96.800, 32.780), "boston": (-71.058, 42.357), "charlotte": (-80.843, 35.227),
    "nashville": (-86.781, 36.162), "kansas_city": (-94.583, 39.100), "oklahoma_city": (-97.515, 35.468),
    "salt_lake": (-111.891, 40.763), "las_vegas": (-115.172, 36.114), "austin": (-97.743, 30.268), "detroit": (-83.046, 42.331),
    "st_louis": (-90.190, 38.627), "indianapolis": (-86.158, 39.768), "milwaukee": (-87.906, 43.039), "baltimore": (-76.612, 39.290),
    "new_orleans": (-90.071, 29.951), "jacksonville": (-81.656, 30.329), "memphis": (-90.049, 35.149),
    "omaha": (-95.936, 41.258), "buffalo": (-78.878, 42.886), "birmingham": (-86.809, 33.519), "el_paso": (-106.487, 31.759),
    "corpus_christi": (-97.396, 27.800), "norfolk": (-76.287, 36.847), "madison": (-89.384, 43.074)}
# Removed: tampa (2007 survey in vertical feet; near sea level the FABDEM ratio test cannot detect it) and san_diego
# (DSM and DTM products disagree by hundreds of metres).
SPLIT = {"dallas": "test", "charlotte": "test", "nashville": "val", "st_louis": "val"}
# URBAN_EXTRA=1 builds the separate "urban2" set instead: more downtowns, training only, so the urban val/test cities
# above and their tiles are untouched. Probed 2026-12-13: each has 3DEP DSM/DTM/HAG on Planetary Computer and is
# > 74 km from every benchmark site (Knoxville, San Antonio and San Jose were left out for that reason). Most
# large-skyline cities (Chicago, Seattle, Atlanta, Miami, Los Angeles, Minneapolis) have no 3DEP LiDAR there.
EXTRA_CITIES = {
    "louisville": (-85.758, 38.253), "sacramento": (-121.494, 38.576), "richmond": (-77.436, 37.541), "tulsa": (-95.992, 36.154),
    "hartford": (-72.683, 41.764), "little_rock": (-92.290, 34.746), "baton_rouge": (-91.187, 30.451), "mobile": (-88.043, 30.692),
    "honolulu": (-157.861, 21.307), "toledo": (-83.537, 41.654), "albany": (-73.754, 42.652), "albuquerque": (-106.651, 35.085),
    "grand_rapids": (-85.668, 42.963), "syracuse": (-76.150, 43.048), "jackson": (-90.185, 32.299), "shreveport": (-93.750, 32.513),
    "tucson": (-110.969, 32.222)}
EXTRA = os.environ.get("URBAN_EXTRA") == "1"
PREFIX = "urban2" if EXTRA else "urban"
if EXTRA:
    CITIES, SPLIT = EXTRA_CITIES, {}
PER_CITY = int(os.environ.get("URBAN_TILES", 110)); RADIUS_DEG = 0.02  # ~2.2 km around the centre
if os.environ.get("URBAN_CITIES"):  # local smoke tests: a subset of cities
    CITIES = {k: v for k, v in CITIES.items() if k in os.environ["URBAN_CITIES"].split(",")}

def _bump(reasons, k, n=1):
    reasons[k] = reasons.get(k, 0) + n

def city_tiles(name):
    """Windows drawn uniformly over the city box, each read from a LiDAR tile that fully contains it.
    (The first version clamped windows to the edge of whichever tile the search returned first, so a city whose
    downtown sat in another tile got the same edge strip, or open water, a hundred times.)"""
    cx, cy = CITIES[name]
    out, reasons, seen = [], {}, set()
    rng = random.Random(sum(map(ord, name)))  # deterministic per city
    box = [cx - RADIUS_DEG, cy - RADIUS_DEG, cx + RADIUS_DEG, cy + RADIUS_DEG]
    items = post(f"{STAC}/search", {"collections": ["3dep-lidar-dsm"], "bbox": box, "limit": 50})["features"]
    items.sort(key=lambda f: f["properties"].get("datetime") or f["properties"].get("start_datetime") or "", reverse=True)
    opened = {}

    def layers(f):  # (dsm, dtm, hag, same_grid) for one LiDAR tile, opened once
        if f["id"] not in opened:
            try:
                dtm_item = get(f"{STAC}/collections/3dep-lidar-dtm/items/{f['id'].replace('-dsm-', '-dtm-')}")
                hag_item = get(f"{STAC}/collections/3dep-lidar-hag/items/{f['id'].replace('-dsm-', '-hag-')}")
                ds = [rasterio.open(sign(i["assets"]["data"]["href"])) for i in (f, dtm_item, hag_item)]
                same = all(d.transform == ds[0].transform and d.shape == ds[0].shape for d in ds[1:])
                opened[f["id"]] = (*ds, same)
            except Exception:
                opened[f["id"]] = None
        return opened[f["id"]]

    def read_on(ds, win, dsm, same_grid):  # read a layer on the DSM window grid (resampled if its own grid differs)
        if same_grid:
            return ds.read(1, window=win, masked=True).filled(np.nan).astype(np.float32)
        o = np.full((win.height, win.width), np.nan, np.float32)
        reproject(rasterio.band(ds, 1), o, dst_transform=rasterio.windows.transform(win, dsm.transform), dst_crs=dsm.crs,
                  resampling=Resampling.bilinear, src_nodata=ds.nodata, dst_nodata=np.nan)
        return o

    tries = 0
    try:
        while len(out) < PER_CITY and tries < PER_CITY * 10:
            tries += 1
            try:  # one failed read (network, broken COG tile) skips this window instead of ending the build
                if EXTRA:  # concentrate on the tall core: normal around the centre (sd = half the radius), clipped to the box
                    px = min(max(rng.gauss(cx, RADIUS_DEG / 2), box[0]), box[2]); py = min(max(rng.gauss(cy, RADIUS_DEG / 2), box[1]), box[3])
                else:
                    px, py = rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])
                f = next((f for f in items if f["bbox"][0] < px < f["bbox"][2] and f["bbox"][1] < py < f["bbox"][3]), None)
                if f is None:
                    _bump(reasons, "no lidar"); continue
                L = layers(f)
                if L is None:
                    _bump(reasons, "missing dtm/hag"); continue
                dsm, dtm, hag, same_grid = L
                tile_px = int(round(S * GSD / abs(dsm.transform.a)))
                (x,), (y,) = rasterio.warp.transform("EPSG:4326", dsm.crs, [px], [py]); r, c = dsm.index(x, y)
                r0, c0 = r - tile_px // 2, c - tile_px // 2
                if r0 < 0 or c0 < 0 or r0 + tile_px > dsm.height or c0 + tile_px > dsm.width:
                    _bump(reasons, "crosses tile edge"); continue
                key = (f["id"], r0 * 4 // tile_px, c0 * 4 // tile_px)  # at most one window per quarter-tile cell
                if key in seen:
                    _bump(reasons, "near duplicate"); continue
                seen.add(key)
                win = rasterio.windows.Window(c0, r0, tile_px, tile_px)
                a = dsm.read(1, window=win, masked=True).filled(np.nan).astype(np.float32)
                b = read_on(dtm, win, dsm, same_grid); h = read_on(hag, win, dsm, same_grid)
                if np.isnan(a).mean() > 0.01 or np.isnan(b).mean() > 0.3:
                    _bump(reasons, "nodata"); continue
                wb = rasterio.windows.bounds(win, dsm.transform); wtr = rasterio.windows.transform(win, dsm.transform)
                geo = transform_bounds(dsm.crs, "EPSG:4326", *wb)
                fab = np.full(a.shape, np.nan, np.float32)
                with rasterio.open(fabdem_url(math.floor((geo[1] + geo[3]) / 2), math.floor((geo[0] + geo[2]) / 2))) as fb:
                    reproject(rasterio.band(fb, 1), fab, dst_transform=wtr, dst_crs=dsm.crs, resampling=Resampling.bilinear, dst_nodata=np.nan)
                off = float(np.nanmedian(b - fab))
                if np.isfinite(off) and abs(off) > 5:
                    # some older projects store elevations in US survey feet: check the ratio before giving up
                    ratio = float(np.nanmedian(b / np.where(np.abs(fab) > 20, fab, np.nan)))
                    if 3.1 < ratio < 3.45:
                        a, b, h = a / 3.2808399, b / 3.2808399, h / 3.2808399
                        off = float(np.nanmedian(b - fab))
                        _bump(reasons, "converted from feet")
                if not np.isfinite(off) or abs(off) > 5:
                    _bump(reasons, "DTM off FABDEM"); continue
                # robust ground: LiDAR DTM unless it sits > 4 m above FABDEM (building remnants under towers)
                ground = np.where(~np.isfinite(b) | (b - (fab + off) > 4), fab + off, b)  # also fill DTM holes under large roofs
                lift = (b + h) - a
                top = np.where(np.isfinite(lift) & (lift > 0) & (lift <= 40), b + h, a)  # same top-surface rule as the benchmark
                top = np.where(np.isfinite(top), top, a)
                nd = top - ground
                if np.nanmax(nd) > 450 or (nd < -2).mean() > 0.03:
                    _bump(reasons, "implausible"); continue
                naips = post(f"{STAC}/search", {"collections": ["naip"], "bbox": list(geo), "limit": 20})["features"]
                naips = [n for n in naips if n["bbox"][0] <= geo[0] and n["bbox"][1] <= geo[1] and n["bbox"][2] >= geo[2] and n["bbox"][3] >= geo[3]]
                if not naips:
                    _bump(reasons, "no naip"); continue
                ly = int((f["properties"].get("datetime") or f["properties"].get("start_datetime") or "2018")[:4])
                n = min(naips, key=lambda n: abs(int(n["properties"]["datetime"][:4]) - ly))
                dst_tr = rasterio.Affine(GSD, 0, wb[0], 0, -GSD, wb[3])
                with rasterio.open(sign(n["assets"]["image"]["href"])) as nai:
                    rgb = np.zeros((3, S, S), np.uint8)
                    for i in range(3):
                        reproject(rasterio.band(nai, i + 1), rgb[i], dst_transform=dst_tr, dst_crs=dsm.crs, resampling=Resampling.average)
                if (rgb.max(0) == 0).mean() > 0.01:
                    _bump(reasons, "naip gap"); continue
                ndS = np.zeros((S, S), np.float32)
                reproject(nd, ndS, src_transform=wtr, src_crs=dsm.crs, dst_transform=dst_tr, dst_crs=dsm.crs, resampling=Resampling.bilinear)
                out.append((np.moveaxis(rgb, 0, -1), ndS, dict(city=name, naip=n["id"], lidar=f["id"], naip_year=int(n["properties"]["datetime"][:4]),
                                                              lidar_year=ly, p99=float(np.nanpercentile(nd, 99)),
                                                              lon=round((geo[0] + geo[2]) / 2, 5), lat=round((geo[1] + geo[3]) / 2, 5))))
            except Exception as e:
                _bump(reasons, f"read error: {type(e).__name__}"); continue
    finally:
        for L in opened.values():
            for d in (L[:3] if L else ()):
                d.close()
    # city-level checks: a downtown whose windows are flat, or whose terrain mostly disagrees with FABDEM (wrong units
    # or datum), is a broken survey; drop the whole city rather than teach the model from it
    if out and float(np.median([t[2]["p99"] for t in out])) < 3:
        _bump(reasons, "city dropped: flat labels", len(out)); out = []
    if out and reasons.get("DTM off FABDEM", 0) > len(out):
        _bump(reasons, "city dropped: units or datum", len(out)); out = []
    return name, out, reasons

tiles, rej = [], {}
with ThreadPoolExecutor(4 if EXTRA else 8) as ex:
    for name, out, reasons in ex.map(city_tiles, list(CITIES)):
        tiles += out
        for k, v in reasons.items(): rej[k] = rej.get(k, 0) + v
        log(f"{name}: {len(out)} tiles, p99 heights {[round(t[2]['p99']) for t in out][:8]}, rejected {reasons}")
n = len(tiles)
X = np.lib.format.open_memmap(f"{OUT}/{PREFIX}_rgb.npy", "w+", np.uint8, (n, S, S, 3))
Y = np.lib.format.open_memmap(f"{OUT}/{PREFIX}_agl.npy", "w+", np.float16, (n, S, S))
for i, (a, b, _) in enumerate(tiles):
    X[i] = a; Y[i] = np.clip(b, -5, 450)
X.flush(); Y.flush()
split = [SPLIT.get(t[2]["city"], "train") for t in tiles]
agl = np.asarray(Y, np.float32)
json.dump(dict(n=n, gsd=GSD, size=S, split=split, tiles=[t[2] for t in tiles], rejected=rej,
               frac_px_over_40m=float((agl > 40).mean()), frac_px_over_100m=float((agl > 100).mean()),
               runtime_min=(time.time() - T0) / 60), open(f"{OUT}/{PREFIX}_meta.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
order = np.argsort([-t[2]["p99"] for t in tiles])[:8]
fig, ax = plt.subplots(4, 4, figsize=(16, 16))
for k, i in enumerate(order):
    r, c = divmod(k, 2)
    ax[r, 2 * c].imshow(X[i]); ax[r, 2 * c].set_title(tiles[i][2]["city"])
    im = ax[r, 2 * c + 1].imshow(agl[i], vmin=0, vmax=150); ax[r, 2 * c + 1].set_title(f"nDSM p99 {tiles[i][2]['p99']:.0f} m")
for a_ in ax.ravel(): a_.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/{PREFIX}_montage.png", dpi=50)
log("DONE", n, "tiles; >40 m px:", float((agl > 40).mean()))
