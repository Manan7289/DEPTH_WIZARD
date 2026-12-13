"""Score checkpoints on the held-out test splits exported by kaggle/test_export (naip, urban, world, linz).

    python bench/eval_heldout.py --data DIR --model v3a-base --model v8-base=path/to/best.pt --out results.json

--split val scores the validation tiles instead; --save-preds DIR keeps every prediction (float16) so blending and
calibration can be fitted offline (bench/fit_postprocess.py); --pre applies an image preprocessing step first.

Every model goes through the app's own HeightModel.predict, so the numbers match what users get. Errors are pooled
over all valid pixels of a set, then split by LiDAR height band and by city or region.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from depthwizard.model import HeightModel  # noqa: E402

BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 1e4)]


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
    if stride > 1:  # every Nth tile: a quick sample that still covers every city
        rgb, gt, groups = rgb[::stride], gt[::stride], groups[::stride]
    if limit:
        rgb, gt, groups = rgb[:limit], gt[:limit], groups[:limit]
    return rgb, gt, groups


def score(model, rgb, gt, groups, tta, pre="none", keep=None):
    total, bands, by_group = Acc(), {f"{lo}-{hi if hi < 1e4 else 'inf'}m": Acc() for lo, hi in BANDS}, {}
    for i, (x, g, grp) in enumerate(zip(rgb, gt, groups)):
        p = model.predict(preprocess(x, pre), n_tta=tta)[0]
        if keep is not None:
            keep[i] = p
        v = np.isfinite(g); e = p[v] - g[v]; gv = g[v]
        total.add(e); by_group.setdefault(grp, Acc()).add(e)
        for (lo, hi), acc in zip(BANDS, bands.values()):
            acc.add(e[(gv >= lo) & (gv < hi)])
    return dict(all=total.out(), by_height={k: a.out() for k, a in bands.items() if a.n > 100},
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
    ap.add_argument("--resume", action="store_true",
                    help="skip a set/model already scored in --out whose --save-preds file exists (restart after a stop)")
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    res.setdefault("tta", a.tta)
    sets = {s: load_set(a.data, s, a.limit, a.split, a.stride) for s in a.sets.split(",") if (a.data / f"{s}_{a.split}.npz").exists()}
    for spec in a.model:
        label, _, path = spec.partition("=")
        model = HeightModel(path or label, threads=a.threads)
        for s, (rgb, gt, groups) in sets.items():
            if a.resume and a.save_preds and label in res.get(s, {}) and (a.save_preds / f"{s}_{a.split}_{label}.npy").exists():
                print(f"{label:10s} {s:6s} already done, skipped", flush=True); continue
            t0 = time.time()
            keep = np.zeros(rgb.shape[:3], np.float16) if a.save_preds else None
            r = score(model, rgb, gt, groups, a.tta, a.pre, keep)
            r["n_tiles"] = len(rgb); r["seconds"] = round(time.time() - t0); r["pre"] = a.pre
            res.setdefault(s, {})[label] = r
            if keep is not None:
                a.save_preds.mkdir(parents=True, exist_ok=True); np.save(a.save_preds / f"{s}_{a.split}_{label}.npy", keep)
            print(f"{label:10s} {s:6s} tiles={len(rgb):4d} {r['all']} ({r['seconds']} s)", flush=True)
            a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
