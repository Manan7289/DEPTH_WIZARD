# Copy the val and test splits of each extra dataset (naip, urban, world, linz), plus a fixed random sample of GAMUS
# val and test tiles, into one small file per set and split. Any checkpoint, including ones trained on other
# accounts, can then be scored locally with bench/eval_heldout.py, and post-processing (calibration, blending) can be
# fitted on val and checked on test.
# Heights are stored as uint16 decimetres (65535 = no data): 0.1 m steps, far below the errors being measured.
import glob, json, os
import numpy as np

OUT = "/kaggle/working"
GAMUS_SAMPLE = 300


def write(name, split, rgb, agl, index, tiles, extra=None):
    agl = np.asarray(agl, dtype=np.float32)
    dm = np.where(np.isfinite(agl), np.clip(np.round(agl * 10), 0, 65534), 65535).astype(np.uint16)
    np.savez_compressed(f"{OUT}/{name}_{split}.npz", rgb=np.ascontiguousarray(rgb), agl_dm=dm, index=np.asarray(index))
    json.dump(dict(name=name, split=split, n=len(index), tiles=tiles, **(extra or {})), open(f"{OUT}/{name}_{split}.json", "w"))
    print(name, split, len(index), "tiles", round(os.path.getsize(f"{OUT}/{name}_{split}.npz") / 1e6), "MB", flush=True)


for name in ("naip", "urban", "world", "linz"):
    mp = glob.glob(f"/kaggle/input/**/{name}_meta.json", recursive=True)
    if not mp:
        print(name, "missing"); continue
    nd = os.path.dirname(mp[0]); meta = json.load(open(mp[0])); sp = np.array(meta["split"])
    X = np.load(f"{nd}/{name}_rgb.npy", mmap_mode="r"); Y = np.load(f"{nd}/{name}_agl.npy", mmap_mode="r")
    for split in ("val", "test"):
        ix = np.flatnonzero(sp == split)
        tiles = [meta["tiles"][i] for i in ix] if "tiles" in meta else [{} for _ in ix]
        write(name, split, X[ix], Y[ix], ix, tiles, dict(gsd=meta.get("gsd")))

# GAMUS (prep kernel output: meta.json + <split>_rgb.npy / <split>_agl.npy); group tiles by city (id prefix)
mp = glob.glob("/kaggle/input/**/meta.json", recursive=True)
mp = [m for m in mp if os.path.exists(os.path.join(os.path.dirname(m), "val_rgb.npy"))]
if mp:
    D = os.path.dirname(mp[0]); M = json.load(open(mp[0]))
    for split in ("val", "test"):
        m = M["splits"][split]; ok = [k for k, f in enumerate(m["ok"]) if f]
        ix = np.sort(np.random.RandomState(7).choice(ok, min(GAMUS_SAMPLE, len(ok)), replace=False))
        X = np.load(f"{D}/{split}_rgb.npy", mmap_mode="r"); Y = np.load(f"{D}/{split}_agl.npy", mmap_mode="r")
        write("gamus", split, X[ix], Y[ix], ix, [{"city": m["ids"][k].split("_")[0], "id": m["ids"][k]} for k in ix])
else:
    print("gamus missing")
