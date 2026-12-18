"""Score checkpoints on the held-out test splits exported by kaggle/test_export (naip, urban, world, linz).

    python bench/eval_heldout.py --data DIR --model v3a-base --model v8-base=path/to/best.pt --out results.json

--split val scores the validation tiles instead; --save-preds DIR keeps every prediction (float16) so blending and
calibration can be fitted offline (bench/fit_postprocess.py); --pre applies an image preprocessing step first.

Every model goes through the app's own HeightModel.predict, so the numbers match what users get. Errors are pooled
over all valid pixels of a set, then split by LiDAR height band and by city or region.

"area_mae" is the push-gate number since December 2026: every ~5 m ground cell counts once, however many test tiles
cover it. The LINZ test windows overlap (Auckland's CBD was sampled about 6 times over), so the plain pixel MAE
over-weights a few towers. Tiles without a stored position (GAMUS) are disjoint and count as they are.
--from-preds DIR rescores predictions saved earlier with --save-preds instead of running the model.
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from depthwizard.model import HeightModel  # noqa: E402

BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 1e4)]
GSD, CELL = 0.66, 8  # metres per pixel; ground cell = 8 x 8 px (5.3 m)


class Acc:
    """Running sums for RMSE / MAE / bias without keeping predictions."""

    def __init__(self):
        self.n = 0; self.s = 0.0; self.s2 = 0.0; self.sa = 0.0

    def add(self, e):
        self.n += e.size; self.s += float(e.sum()); self.s2 += float((e ** 2).sum()); self.sa += float(np.abs(e).sum())

    def out(self):
        if not self.n:
            return None
        return dict(rmse=round((self.s2 / self.n) ** 0.5, 3), mae=round(self.sa / self.n, 3), bias=round(self.s / self.n, 3), n_px=self.n)


class AreaAcc:
    """MAE with each ground cell counted once: per cell, the mean error over every tile pixel that covers it."""

    def __init__(self):
        self.se = defaultdict(float); self.sn = defaultdict(float)

    def add(self, key0, err_abs, valid):
        """key0 = (group, row0, col0) of the tile's top-left cell, or (tile index,) for tiles without a position."""
        h, w = err_abs.shape; c = CELL
        es = np.where(valid, err_abs, 0).reshape(h // c, c, w // c, c).sum((1, 3))
        ns = valid.reshape(h // c, c, w // c, c).sum((1, 3))
        for a, b in zip(*np.nonzero(ns)):
            k = (*key0[:-2], key0[-2] + a, key0[-1] + b) if len(key0) == 3 else (*key0, a, b)
            self.se[k] += float(es[a, b]); self.sn[k] += float(ns[a, b])

    def out(self):
        if not self.se:
            return None
        cell = np.array([self.se[k] / self.sn[k] for k in self.se])
        return round(float(cell.mean()), 3)


def cell_key(i: int, tile: dict, size: int = 512):
    """Top-left ground cell of a tile. NZTM / Lambert tiles store x, y (top-left, metres); NAIP tiles store a centre
    lon/lat, turned into local metres (cells only need to line up between overlapping tiles of one city)."""
    grp = tile.get("city") or tile.get("country") or tile.get("region") or ""
    if "x" in tile:
        x, y = float(tile["x"]), float(tile["y"])
    elif "lon" in tile:
        x = tile["lon"] * 111320 * np.cos(np.radians(tile["lat"])) - size * GSD / 2
        y = tile["lat"] * 110540 + size * GSD / 2
    else:
        return (i,)
    return (grp, int(round(-y / (GSD * CELL))), int(round(x / (GSD * CELL))))


def preprocess(rgb: np.ndarray, kind: str) -> np.ndarray:
    """Candidate input normalisations, applied per tile (uint8 HxWx3 in and out)."""
    if kind == "none":
        return rgb
    x = rgb.astype(np.float32)
    if kind == "stretch":  # per-channel 1-99 percentile stretch (auto-contrast)
        lo, hi = np.percentile(x.reshape(-1, 3), [1, 99], axis=0)
        x = (x - lo) / np.maximum(hi - lo, 1) * 255
    elif kind == "grayworld":  # equalise channel means (white balance)
        m = x.reshape(-1, 3).mean(0); x = x * (m.mean() / np.maximum(m, 1))
    elif kind == "lumstretch":  # one 1-99 percentile stretch on brightness, colours kept
        lum = x.mean(2); lo, hi = np.percentile(lum, [1, 99]); x = (x - lo) / max(hi - lo, 1) * 255
    elif kind == "unsharp":
        from PIL import Image, ImageFilter
        return np.asarray(Image.fromarray(rgb).filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2)))
    elif kind == "smooth":
        from PIL import Image, ImageFilter
        return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(0.7)))
    else:
        raise ValueError(f"unknown preprocessing {kind}")
    return np.clip(x, 0, 255).astype(np.uint8)


def load_set(data: Path, name: str, limit: int | None, split: str = "test", stride: int = 1):
    z = np.load(data / f"{name}_{split}.npz"); meta = json.load(open(data / f"{name}_{split}.json"))
    rgb, dm = z["rgb"], z["agl_dm"]
    gt = np.where(dm == 65535, np.nan, dm.astype(np.float32) / 10)
    groups = [t.get("city") or t.get("region") or t.get("site") or "all" for t in meta["tiles"]]
    keys = [cell_key(i, t, rgb.shape[1]) for i, t in enumerate(meta["tiles"])]
    if stride > 1:  # every Nth tile: a quick sample that still covers every city
        rgb, gt, groups, keys = rgb[::stride], gt[::stride], groups[::stride], keys[::stride]
    if limit:
        rgb, gt, groups, keys = rgb[:limit], gt[:limit], groups[:limit], keys[:limit]
    return rgb, gt, groups, keys


def score(model, rgb, gt, groups, keys, tta, pre="none", keep=None, preds=None):
    """preds: predictions saved earlier (N x H x W); when given, the model is not run."""
    total, bands, by_group = Acc(), {f"{lo}-{hi if hi < 1e4 else 'inf'}m": Acc() for lo, hi in BANDS}, {}
    area = AreaAcc()
    for i, (x, g, grp) in enumerate(zip(rgb, gt, groups)):
        p = preds[i].astype(np.float32) if preds is not None else model.predict(preprocess(x, pre), n_tta=tta)[0]
        if keep is not None:
            keep[i] = p
        v = np.isfinite(g); e = p[v] - g[v]; gv = g[v]
        total.add(e); by_group.setdefault(grp, Acc()).add(e)
        area.add(keys[i], np.abs(np.where(v, p - np.nan_to_num(g), 0)), v)
        for (lo, hi), acc in zip(BANDS, bands.values()):
            acc.add(e[(gv >= lo) & (gv < hi)])
    return dict(all=total.out(), area_mae=area.out(), by_height={k: a.out() for k, a in bands.items() if a.n > 100},
                by_group={k: a.out() for k, a in sorted(by_group.items())})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, type=Path, help="folder with <set>_test.npz and <set>_test.json")
    ap.add_argument("--model", action="append", required=True, help="registry name or LABEL=path/to/best.pt; repeatable")
    ap.add_argument("--sets", default="urban,linz,naip,world")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--pre", default="none", help="none, stretch, grayworld, lumstretch, unsharp or smooth")
    ap.add_argument("--save-preds", type=Path, help="folder for <set>_<split>_<label>.npy predictions (float16)")
    ap.add_argument("--tta", type=int, default=1, help="views per tile (the app uses 4; 1 is enough to rank models)")
    ap.add_argument("--limit", type=int, help="first N tiles per set, for a quick run")
    ap.add_argument("--stride", type=int, default=1, help="use every Nth tile")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--from-preds", type=Path,
                    help="rescore <set>_<split>_<label>.npy saved earlier with --save-preds; the model is not loaded")
    ap.add_argument("--resume", action="store_true",
                    help="skip a set/model already scored in --out whose --save-preds file exists (restart after a stop)")
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    res.setdefault("tta", a.tta)
    sets = {s: load_set(a.data, s, a.limit, a.split, a.stride) for s in a.sets.split(",") if (a.data / f"{s}_{a.split}.npz").exists()}
    for spec in a.model:
        label, _, path = spec.partition("=")
        model = None if a.from_preds else HeightModel(path or label, threads=a.threads)
        for s, (rgb, gt, groups, keys) in sets.items():
            if a.resume and a.save_preds and label in res.get(s, {}) and (a.save_preds / f"{s}_{a.split}_{label}.npy").exists():
                print(f"{label:10s} {s:6s} already done, skipped", flush=True); continue
            t0 = time.time()
            keep = np.zeros(rgb.shape[:3], np.float16) if a.save_preds else None
            preds = None
            if a.from_preds:
                pf = a.from_preds / f"{s}_{a.split}_{label}.npy"
                if not pf.exists():
                    print(f"{label:10s} {s:6s} {pf.name} not found, skipped", flush=True); continue
                preds = np.load(pf, mmap_mode="r")
                if len(preds) != len(rgb):
                    print(f"{label:10s} {s:6s} {pf.name} has {len(preds)} tiles, set has {len(rgb)}, skipped", flush=True)
                    continue
            r = score(model, rgb, gt, groups, keys, a.tta, a.pre, keep, preds)
            r["n_tiles"] = len(rgb); r["seconds"] = round(time.time() - t0); r["pre"] = a.pre
            res.setdefault(s, {})[label] = r
            if keep is not None:
                a.save_preds.mkdir(parents=True, exist_ok=True); np.save(a.save_preds / f"{s}_{a.split}_{label}.npy", keep)
            print(f"{label:10s} {s:6s} tiles={len(rgb):4d} {r['all']} area_mae={r['area_mae']} ({r['seconds']} s)", flush=True)
            a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
