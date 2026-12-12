"""Fit post-processing on validation tiles, then score it on test tiles.

    python bench/fit_postprocess.py --data DIR --preds DIR --a v3a-base --b v8-base --out fit.json

Uses predictions saved by `bench/eval_heldout.py --save-preds` for both splits. Methods:

  a, b            each model alone
  mean            (a + b) / 2
  blend           w(h) * a + (1 - w(h)) * b, h = (a + b) / 2, one least-squares weight per height bin
  cal_a, cal_b    monotone calibration curve E[true | prediction] (pool-adjacent-violators over prediction bins)
  blend_cal       calibration curve applied to the blend

Every set gets equal weight in the fit, whatever its size, so no one region dominates. Nothing is fitted on test.
"""
import argparse, json
from pathlib import Path

import numpy as np

EDGES = np.array([0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 60, 90, 1e4])  # height bins for the blend weight
CAL_EDGES = np.concatenate([np.arange(0, 10, 0.5), np.arange(10, 40, 1), np.arange(40, 120, 4), [160, 250, 1e4]])
BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 1e4)]


def load(data, preds, s, split, a, b, stride=1):
    z = np.load(data / f"{s}_{split}.npz"); dm = z["agl_dm"][::stride]
    y = np.where(dm == 65535, np.nan, dm.astype(np.float32) / 10)
    pa = np.load(preds / f"{s}_{split}_{a}.npy").astype(np.float32)
    pb = np.load(preds / f"{s}_{split}_{b}.npy").astype(np.float32)
    v = np.isfinite(y)
    return pa[v], pb[v], y[v], z["index"][::stride], v


def pav(means, weights):
    """Weighted pool-adjacent-violators: the non-decreasing sequence closest to `means`."""
    vals, wts, cnt = [], [], []
    for m, w in zip(means, weights):
        vals.append(m); wts.append(w); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w2 = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w2; wts[-2] = w2; cnt[-2] += cnt[-1]
            del vals[-1], wts[-1], cnt[-1]
    return np.repeat(vals, cnt)


class Curve:
    """Piecewise-linear map through (mean prediction, calibrated value) knots; slope 1 beyond the last knot."""

    def __init__(self, xk, yk):
        self.xk, self.yk = np.asarray(xk, float), np.asarray(yk, float)

    def __call__(self, p):
        return np.interp(p, self.xk, self.yk) + np.where(p > self.xk[-1], p - self.xk[-1], 0)


def fit_curve(stats):
    """stats: list of (prediction, truth, weight) per set."""
    nb = len(CAL_EDGES) - 1; sx = np.zeros(nb); sy = np.zeros(nb); sw = np.zeros(nb)
    for p, y, w in stats:
        k = np.clip(np.searchsorted(CAL_EDGES, p, side="right") - 1, 0, nb - 1)
        sx += np.bincount(k, p, nb) * w; sy += np.bincount(k, y, nb) * w; sw += np.bincount(k, minlength=nb) * w
    ok = sw > 0
    xk = sx[ok] / sw[ok]; yk = pav(sy[ok] / sw[ok], sw[ok])
    return Curve(np.r_[0, xk], np.r_[max(0.0, min(yk[0], xk[0])), yk])


def fit_blend(stats):
    nb = len(EDGES) - 1; num = np.zeros(nb); den = np.zeros(nb); hs = np.zeros(nb); cnt = np.zeros(nb)
    for pa, pb, y, w in stats:
        h = (pa + pb) / 2; k = np.clip(np.searchsorted(EDGES, h, side="right") - 1, 0, nb - 1); d = pa - pb
        num += np.bincount(k, d * (y - pb), nb) * w; den += np.bincount(k, d * d, nb) * w
        hs += np.bincount(k, h, nb) * w; cnt += np.bincount(k, minlength=nb) * w
    ok = den > 0
    return hs[ok] / cnt[ok], np.clip(num[ok] / den[ok], 0, 1)


def metrics(p, y):
    e = p - y; r = dict(rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()), bias=float(e.mean()))
    r["by_height_mae"] = {f"{lo}-{hi if hi < 1e4 else 'inf'}": round(float(np.abs(e[(y >= lo) & (y < hi)]).mean()), 3)
                          for lo, hi in BANDS if ((y >= lo) & (y < hi)).sum() > 100}
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--sets", default="gamus,urban,linz,naip,world")
    ap.add_argument("--exclude", type=Path, help="JSON {set: [tile index, ...]}: also score test without these tiles")
    ap.add_argument("--val-stride", type=int, default=1, help="the --stride the val predictions were saved with")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sets = [s for s in a.sets.split(",") if (a.preds / f"{s}_val_{a.a}.npy").exists() and (a.preds / f"{s}_val_{a.b}.npy").exists()]
    val = {s: load(a.data, a.preds, s, "val", a.a, a.b, a.val_stride)[:3] for s in sets}
    wt = {s: 1.0 / len(val[s][2]) for s in sets}
    cal_a = fit_curve([(v[0], v[2], wt[s]) for s, v in val.items()])
    cal_b = fit_curve([(v[1], v[2], wt[s]) for s, v in val.items()])
    hk, wk = fit_blend([(v[0], v[1], v[2], wt[s]) for s, v in val.items()])

    def blend(pa, pb):
        w = np.interp((pa + pb) / 2, hk, wk)
        return w * pa + (1 - w) * pb

    cal_bl = fit_curve([(blend(v[0], v[1]), v[2], wt[s]) for s, v in val.items()])
    methods = {"a": lambda pa, pb: pa, "b": lambda pa, pb: pb, "mean": lambda pa, pb: (pa + pb) / 2,
               "blend": blend, "cal_a": lambda pa, pb: cal_a(pa), "cal_b": lambda pa, pb: cal_b(pb),
               "blend_cal": lambda pa, pb: cal_bl(blend(pa, pb))}
    excl = json.loads(a.exclude.read_text()) if a.exclude else {}
    res = dict(models=dict(a=a.a, b=a.b), fit_sets=sets,
               blend=dict(h=hk.round(3).tolist(), w_a=wk.round(4).tolist()),
               cal_a=dict(x=cal_a.xk.round(3).tolist(), y=cal_a.yk.round(3).tolist()),
               cal_b=dict(x=cal_b.xk.round(3).tolist(), y=cal_b.yk.round(3).tolist()),
               blend_cal=dict(x=cal_bl.xk.round(3).tolist(), y=cal_bl.yk.round(3).tolist()), test={})
    for s in sets:
        if not (a.preds / f"{s}_test_{a.a}.npy").exists():
            continue
        pa, pb, y, index, v = load(a.data, a.preds, s, "test", a.a, a.b)
        res["test"][s] = {m: metrics(np.clip(f(pa, pb), 0, None), y) for m, f in methods.items()}
        if s in excl:  # also without the listed tiles (e.g. ones a model trained on)
            tile_of_px = np.repeat(np.arange(len(index)), v[0].size)[v.ravel()]
            keep = ~np.isin(index[tile_of_px], excl[s])
            res["test"][f"{s}_clean"] = {m: metrics(np.clip(f(pa[keep], pb[keep]), 0, None), y[keep]) for m, f in methods.items()}
    a.out.write_text(json.dumps(res, indent=1))
    print("blend weight on", a.a, "by height:", dict(zip(hk.round(1).tolist(), wk.round(2).tolist())))
    for s, r in res["test"].items():
        print(f"{s:12s}", "  ".join(f"{m}:{x['rmse']:.3f}/{x['mae']:.3f}" for m, x in r.items()))


if __name__ == "__main__":
    main()
