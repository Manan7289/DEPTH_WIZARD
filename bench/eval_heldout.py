"""Score checkpoints on the held-out test splits exported by kaggle/test_export (naip, urban, world, linz).

    python bench/eval_heldout.py --data DIR --model v3a-base --model v8-base=path/to/best.pt --out results.json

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


def load_set(data: Path, name: str, limit: int | None):
    z = np.load(data / f"{name}_test.npz"); meta = json.load(open(data / f"{name}_test.json"))
    rgb, dm = z["rgb"], z["agl_dm"]
    gt = np.where(dm == 65535, np.nan, dm.astype(np.float32) / 10)
    groups = [t.get("city") or t.get("region") or t.get("site") or "all" for t in meta["tiles"]]
    if limit:
        rgb, gt, groups = rgb[:limit], gt[:limit], groups[:limit]
    return rgb, gt, groups


def score(model, rgb, gt, groups, tta):
    total, bands, by_group = Acc(), {f"{lo}-{hi if hi < 1e4 else 'inf'}m": Acc() for lo, hi in BANDS}, {}
    for x, g, grp in zip(rgb, gt, groups):
        p = model.predict(x, n_tta=tta)[0]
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
    ap.add_argument("--tta", type=int, default=1, help="views per tile (the app uses 4; 1 is enough to rank models)")
    ap.add_argument("--limit", type=int, help="first N tiles per set, for a quick run")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    res.setdefault("tta", a.tta)
    sets = {s: load_set(a.data, s, a.limit) for s in a.sets.split(",") if (a.data / f"{s}_test.npz").exists()}
    for spec in a.model:
        label, _, path = spec.partition("=")
        model = HeightModel(path or label, threads=a.threads)
        for s, (rgb, gt, groups) in sets.items():
            t0 = time.time()
            r = score(model, rgb, gt, groups, a.tta)
            r["n_tiles"] = len(rgb); r["seconds"] = round(time.time() - t0)
            res.setdefault(s, {})[label] = r
            print(f"{label:10s} {s:6s} tiles={len(rgb):4d} {r['all']} ({r['seconds']} s)", flush=True)
            a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
