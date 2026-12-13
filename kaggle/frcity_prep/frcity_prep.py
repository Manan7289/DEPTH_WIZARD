# Build the "frcity" training set: French city cores and business districts, where tall buildings are common
# (La Defense: 9 % of pixels above 40 m, against 2.3 % in the US downtown test cities).
# Source and tile format are the same as the France part of kaggle/world_prep: IGN LiDAR HD "MNH" (height above
# ground, 0.5 m) and BD ORTHO from one WMS on the same grid, cut into 512 x 512 tiles at 0.66 m/px.
# Etalab Open Licence 2.0; the service allows 1 request per second.
#
# Integrity: world_prep splits France by 10 km Lambert-93 block (sha1 hash; < 80 train, < 90 val, else test).
# This set uses the same blocks: a tile in a "test" block is dropped, so the world test set never has a neighbour
# here, and a tile in a "val" block goes to val.
import hashlib, json, os, random, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

OUT = os.environ.get("FRCITY_OUT", "/kaggle/working"); S, GSD = 512, 0.66
T0 = time.time(); random.seed(0); np.random.seed(0)
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)

GEOPF = ("https://data.geopf.fr/wms-r?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS={layer}"
         "&FORMAT=image/geotiff&CRS=EPSG:2154&BBOX={bbox}&WIDTH={w}&HEIGHT={h}&STYLES=")
MNH = "IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
ORTHO = "HR.ORTHOIMAGERY.ORTHOPHOTOS"
# centre (lon, lat), radius in metres, number of 2000 x 2000 px requests (each yields up to 9 tiles)
PLACES = {
    "la_defense": ((2.238, 48.892), 900, 30), "paris_montparnasse": ((2.322, 48.842), 1200, 10),
    "paris_13": ((2.367, 48.826), 1200, 10), "paris_beaugrenelle": ((2.284, 48.849), 1000, 8),
    "paris_bercy": ((2.378, 48.838), 1000, 6), "paris_centre": ((2.345, 48.866), 2500, 12),
    "lyon_part_dieu": ((4.857, 45.761), 1200, 12), "lyon_confluence": ((4.818, 45.741), 1000, 5),
    "marseille_euromed": ((5.366, 43.313), 1500, 10), "lille_euralille": ((3.075, 50.637), 1500, 8),
    "bordeaux": ((-0.570, 44.840), 2000, 6), "toulouse": ((1.444, 43.605), 2000, 6), "nantes": ((-1.553, 47.218), 2000, 6),
    "rennes": ((-1.678, 48.111), 2000, 5), "grenoble": ((5.724, 45.188), 2000, 5), "nice": ((7.262, 43.703), 2000, 5),
    "montpellier": ((3.877, 43.611), 2000, 5), "strasbourg": ((7.752, 48.573), 2000, 5)}
BIG = 2000
if os.environ.get("FRCITY_PLACES"):  # local smoke tests: a subset of places, N requests each
    PLACES = {k: (c, r, int(os.environ.get("FRCITY_REQ", 1))) for k, (c, r, _) in PLACES.items() if k in os.environ["FRCITY_PLACES"].split(",")}

def to_l93(lon, lat):
    from rasterio.warp import transform
    (x,), (y,) = transform("EPSG:4326", "EPSG:2154", [lon], [lat]); return x, y

def split_of(x, y):  # identical to kaggle/world_prep block() + stable_split()
    h = int(hashlib.sha1(f"FR_{int(x) // 10000}_{int(y) // 10000}".encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"

_last, _lock = [0.0], threading.Lock()
MAX_MIN = float(os.environ.get("FRCITY_MAX_MIN", 540))  # stop starting new requests after 9 h (Kaggle limit is 12 h)
def fetch(url, timeout=180, tries=3):
    for k in range(tries):
        with _lock:  # requests start at most once per 1.1 s across all threads (server limit: 1/s)
            wait = _last[0] + 1.1 - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))

def read_tif(buf):
    import rasterio
    with rasterio.MemoryFile(buf) as m, m.open() as ds:
        return ds.read()

def one_request(job):
    name, (cx, cy), rad, seed = job
    if (time.time() - T0) / 60 > MAX_MIN:
        return name, [], {"time budget": 1}
    rnd = random.Random(seed); span = BIG * GSD; out, dropped = [], {}
    x = cx + rnd.uniform(-rad, rad) - span / 2; y = cy + rnd.uniform(-rad, rad) - span / 2
    bbox = f"{x:.1f},{y:.1f},{x + span:.1f},{y + span:.1f}"
    try:
        H = read_tif(fetch(GEOPF.format(layer=MNH, bbox=bbox, w=BIG, h=BIG)))[0].astype(np.float32)
        RGB = read_tif(fetch(GEOPF.format(layer=ORTHO, bbox=bbox, w=BIG, h=BIG)))[:3]
    except Exception:
        return name, [], {"fetch": 1}
    H = np.where(H < -100, np.nan, H)
    step = (BIG - S) // 2
    for r in range(0, BIG - S + 1, step):
        for c in range(0, BIG - S + 1, step):
            h = H[r:r + S, c:c + S]; rgb = RGB[:, r:r + S, c:c + S]
            tx, ty = x + (c + S / 2) * GSD, y + span - (r + S / 2) * GSD  # tile centre (row 0 is the north edge)
            sp = split_of(tx, ty)
            if sp == "test":
                dropped["test block"] = dropped.get("test block", 0) + 1; continue
            if not np.isfinite(h).all() or np.nanmax(h) <= 0.5 or np.nanmax(h) > 250:
                dropped["bad height"] = dropped.get("bad height", 0) + 1; continue
            if np.nanpercentile(h, 2) > 1.5 or (rgb.max(0) == 0).mean() > 0.02:
                dropped["no ground / image gap"] = dropped.get("no ground / image gap", 0) + 1; continue
            out.append((np.moveaxis(rgb.astype(np.uint8), 0, -1), h,
                        dict(city=name, x=round(tx), y=round(ty), split=sp, p99=float(np.nanpercentile(h, 99)))))
    return name, out, dropped

jobs = [(name, to_l93(*c), rad, sum(map(ord, name)) * 1000 + i)
        for name, (c, rad, n_req) in PLACES.items() for i in range(n_req)]
tiles, stats, done = [], {}, 0
with ThreadPoolExecutor(3) as ex:
    for name, out, dropped in ex.map(one_request, jobs):
        tiles += out; st = stats.setdefault(name, dict(kept=0, dropped={})); st["kept"] += len(out)
        for k, v in dropped.items(): st["dropped"][k] = st["dropped"].get(k, 0) + v
        done += 1
        if done % 10 == 0 or done == len(jobs): log(f"{done}/{len(jobs)} requests, {len(tiles)} tiles")
for name, st in stats.items(): log(name, st)

n = len(tiles)
X = np.lib.format.open_memmap(f"{OUT}/frcity_rgb.npy", "w+", np.uint8, (n, S, S, 3))
Y = np.lib.format.open_memmap(f"{OUT}/frcity_agl.npy", "w+", np.float16, (n, S, S))
for i, (a, b, _) in enumerate(tiles):
    X[i] = a; Y[i] = np.clip(b, -5, 250)
X.flush(); Y.flush()
agl = np.asarray(Y, np.float32)
json.dump(dict(n=n, gsd=GSD, size=S, split=[t[2]["split"] for t in tiles], tiles=[t[2] for t in tiles], stats=stats,
               frac_px_over_40m=float((agl > 40).mean()), frac_px_over_100m=float((agl > 100).mean()),
               runtime_min=(time.time() - T0) / 60), open(f"{OUT}/frcity_meta.json", "w"), indent=1)
log("DONE", n, "tiles; split", {k: sum(t[2]["split"] == k for t in tiles) for k in ("train", "val")},
    "; >40 m px:", float((agl > 40).mean()))
