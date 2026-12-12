# Copy the test split of each extra dataset (naip, urban, world, linz) into one small file per set, so any
# checkpoint, including ones trained on other accounts, can be scored locally with bench/eval_heldout.py.
# Heights are stored as uint16 decimetres (65535 = no data): 0.1 m steps, far below the errors being measured.
import glob, json, os
import numpy as np

OUT = "/kaggle/working"
for name in ("naip", "urban", "world", "linz"):
    mp = glob.glob(f"/kaggle/input/**/{name}_meta.json", recursive=True)
    if not mp:
        print(name, "missing"); continue
    nd = os.path.dirname(mp[0]); meta = json.load(open(mp[0]))
    ite = np.flatnonzero(np.array(meta["split"]) == "test")
    rgb = np.load(f"{nd}/{name}_rgb.npy", mmap_mode="r")[ite]
    agl = np.load(f"{nd}/{name}_agl.npy", mmap_mode="r")[ite].astype(np.float32)
    dm = np.where(np.isfinite(agl), np.clip(np.round(agl * 10), 0, 65534), 65535).astype(np.uint16)
    tiles = [meta["tiles"][i] for i in ite] if "tiles" in meta else [{} for _ in ite]
    np.savez_compressed(f"{OUT}/{name}_test.npz", rgb=np.ascontiguousarray(rgb), agl_dm=dm, index=ite)
    json.dump(dict(name=name, n=len(ite), gsd=meta.get("gsd"), tiles=tiles), open(f"{OUT}/{name}_test.json", "w"))
    print(name, len(ite), "tiles", round(os.path.getsize(f"{OUT}/{name}_test.npz") / 1e6), "MB", flush=True)
