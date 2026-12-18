"""Split held-out MAE into pixels next to a height step (edges) and pixels in flat or smooth interiors.

    python bench/edge_vs_interior.py --data DIR --preds DIR --model v10 --sets urban,linz,world,naip --out edge.json

Why: if most of the error sits within a few pixels of a roof edge or tree-crown edge, the cause is registration
(building lean, label blur, coarse tokens) and more data or a bigger model will not reach the target. If most of it
is in interiors, the model is getting heights wrong inside objects, which more data can fix.

Inputs are the ones bench/eval_heldout.py already uses:
  --data   folder with <set>_<split>.npz (keys rgb, agl_dm) and <set>_<split>.json   (from kaggle/test_export)
  --preds  folder with <set>_<split>_<label>.npy, written by eval_heldout.py --save-preds (float16, N x H x W)

Definitions. A pixel is an EDGE pixel when the reference height range (max - min) inside the (2d+1) x (2d+1) window
around it is at least --step metres, i.e. it lies within d pixels of a step of that size. Everything else with a valid
reference is INTERIOR. The reference is the LiDAR height, so the split does not depend on the model. d is swept over
--dists (default 1,2,3,5 px = 0.7-3.3 m at 0.66 m/px) so the conclusion does not hinge on one choice.

For each set and model it reports MAE overall, on edge pixels, on interior pixels, the share of pixels and of total
error that are edge, and the MAE that would remain if every edge pixel were predicted perfectly (the interior
contribution). Interior pixels are also split into ground (< --ground m) and raised (>= --ground m): raised
interiors are roof tops and crowns, where an error is a wrong height rather than a misplaced edge.

Predictions must come from the same view count you want to judge (eval_heldout.py --tta 4 for the 4-view gate).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def window_range(g: np.ndarray, d: int) -> np.ndarray:
    """Max - min of g inside a (2d+1)^2 window; NaN pixels are ignored. Pixels with no valid neighbour give 0."""
    hi = np.where(np.isfinite(g), g, -np.inf).astype(np.float32)
    lo = np.where(np.isfinite(g), g, np.inf).astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]; pad[axis] = (d, d)
        hp = np.pad(hi, pad, constant_values=-np.inf); lp = np.pad(lo, pad, constant_values=np.inf)
        n = hi.shape[axis]
        hi = np.max([np.take(hp, range(k, k + n), axis=axis) for k in range(2 * d + 1)], axis=0)
        lo = np.min([np.take(lp, range(k, k + n), axis=axis) for k in range(2 * d + 1)], axis=0)
    r = hi - lo
    return np.where(np.isfinite(r), r, 0.0)


class Sums:
    """Pixel count and summed absolute error, per named bucket."""

    def __init__(self):
        self.n, self.ae = {}, {}

    def add(self, key, err):
        self.n[key] = self.n.get(key, 0) + err.size
        self.ae[key] = self.ae.get(key, 0.0) + float(np.abs(err).sum())

    def mae(self, key):
        return self.ae.get(key, 0.0) / self.n[key] if self.n.get(key) else None


def load_gt(data: Path, name: str, split: str):
    z = np.load(data / f"{name}_{split}.npz"); meta = json.load(open(data / f"{name}_{split}.json"))
    dm = z["agl_dm"]
    gt = np.where(dm == 65535, np.nan, dm.astype(np.float32) / 10)
    groups = [t.get("city") or t.get("region") or t.get("site") or "all" for t in meta["tiles"]]
    return gt, groups


def analyse(pred, gt, groups, dists, step, ground):
    """Returns {dist: {group or 'ALL': Sums}} for one set and model."""
    out = {d: {} for d in dists}
    for p, g, grp in zip(pred, gt, groups):
        valid = np.isfinite(g)
        if not valid.any():
            continue
        e = np.abs(p.astype(np.float32) - np.nan_to_num(g))
        for d in dists:
            edge = window_range(g, d) >= step
            masks = {"edge": valid & edge, "interior_ground": valid & ~edge & (g < ground),
                     "interior_raised": valid & ~edge & (g >= ground), "all": valid}
            for who in ("ALL", grp):
                s = out[d].setdefault(who, Sums())
                for k, m in masks.items():
                    if m.any():
                        s.add(k, e[m])
    return out


def summarise(s: Sums):
    n_all, ae_all = s.n.get("all", 0), s.ae.get("all", 0.0)
    if not n_all:
        return None
    r = dict(n_px=n_all, mae=ae_all / n_all)
    for k in ("edge", "interior_ground", "interior_raised"):
        r[f"mae_{k}"] = s.mae(k)
        r[f"px_share_{k}"] = s.n.get(k, 0) / n_all
        r[f"err_share_{k}"] = s.ae.get(k, 0.0) / ae_all if ae_all else 0.0
    # MAE left if every edge pixel were perfect: only interior error remains, still averaged over all pixels
    r["mae_if_edges_perfect"] = (ae_all - s.ae.get("edge", 0.0)) / n_all
    return r


def fmt(x, pct=False):
    if x is None:
        return "  -  "
    return f"{100 * x:4.0f}%" if pct else f"{x:5.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--model", action="append", required=True, help="label used in the prediction file names; repeatable")
    ap.add_argument("--sets", default="urban,linz,world,naip")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--dists", default="1,2,3,5", help="edge half-widths in pixels, comma separated")
    ap.add_argument("--step", type=float, default=2.0, help="minimum height step in metres that counts as an edge")
    ap.add_argument("--ground", type=float, default=2.0, help="interior pixels below this height count as ground")
    ap.add_argument("--target", type=float, default=2.0, help="MAE target, only used to flag sets in the printout")
    ap.add_argument("--out", type=Path, help="write the full results as JSON")
    a = ap.parse_args()
    dists = [int(x) for x in a.dists.split(",")]
    results = {}
    for name in a.sets.split(","):
        if not (a.data / f"{name}_{a.split}.npz").exists():
            print(f"{name}: no {name}_{a.split}.npz in {a.data}, skipped"); continue
        gt, groups = load_gt(a.data, name, a.split)
        for label in a.model:
            pf = a.preds / f"{name}_{a.split}_{label}.npy"
            if not pf.exists():
                print(f"{name}/{label}: {pf.name} not found (run eval_heldout.py --save-preds), skipped"); continue
            pred = np.load(pf, mmap_mode="r")
            if pred.shape != gt.shape:
                print(f"{name}/{label}: prediction shape {pred.shape} != reference {gt.shape} "
                      "(was eval_heldout.py run with --limit or --stride?), skipped"); continue
            res = analyse(pred, gt, groups, dists, a.step, a.ground)
            results.setdefault(name, {})[label] = {
                str(d): {g: summarise(s) for g, s in sorted(by.items(), key=lambda kv: (kv[0] != "ALL", kv[0]))}
                for d, by in res.items()}
            print(f"\n== {name} / {label}  (edge = within d px of a >= {a.step:g} m step; target MAE {a.target:g} m)")
            print(f"{'d px':>5} {'MAE':>6} {'edge':>6} {'int.gnd':>7} {'int.rsd':>7} | px share edge | err share edge "
                  f"| MAE if edges perfect")
            for d in dists:
                r = results[name][label][str(d)]["ALL"]
                flag = "  <= target" if r["mae_if_edges_perfect"] <= a.target else ""
                print(f"{d:>5} {fmt(r['mae'])} {fmt(r['mae_edge'])} {fmt(r['mae_interior_ground']):>7} "
                      f"{fmt(r['mae_interior_raised']):>7} | {fmt(r['px_share_edge'], True):>13} | "
                      f"{fmt(r['err_share_edge'], True):>14} | {fmt(r['mae_if_edges_perfect']):>5}{flag}")
            d0 = str(dists[len(dists) // 2])
            groups_here = {g: v for g, v in results[name][label][d0].items() if g != "ALL"}
            if len(groups_here) > 1:
                print(f"  per group at d={d0}:")
                for g, r in groups_here.items():
                    print(f"    {g:14s} MAE {fmt(r['mae'])}  edge {fmt(r['mae_edge'])}  "
                          f"err share edge {fmt(r['err_share_edge'], True)}  if edges perfect {fmt(r['mae_if_edges_perfect'])}")
    if a.out:
        a.out.write_text(json.dumps(dict(step=a.step, ground=a.ground, dists=dists, split=a.split, results=results), indent=1))
        print(f"\nwrote {a.out}")
    print("\nReading it: a high 'err share edge' with 'MAE if edges perfect' at or below the target means the gap is "
          "edge registration (lean, label blur, token size), not interior height accuracy. A low share means interior "
          "heights are wrong and training or model changes can still help.")


if __name__ == "__main__":
    main()
