"""Measure inference-side options on 16 held-out GAMUS test tiles (kaggle_output/test_samples.npz, LiDAR ground truth):
dihedral TTA count, multi-scale TTA, and a v3a-base + v5-small ensemble. Prints pooled RMSE / MAE / bias and MAE on
pixels above 20 m. Run from the repo root: python bench/inference_options.py [out.json]"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.getcwd())
from depthwizard.model import HeightModel  # noqa: E402

z = np.load("kaggle_output/test_samples.npz")
rgb, gt = z["rgb"], z["gt"]
valid = np.isfinite(gt)

def score(pred):
    d = (pred - gt)[valid]; g = gt[valid]; tall = g > 20
    return dict(rmse=round(float(np.sqrt((d ** 2).mean())), 3), mae=round(float(np.abs(d).mean()), 3),
                bias=round(float(d.mean()), 3), mae_over_20m=round(float(np.abs(d[tall]).mean()), 3) if tall.any() else None)

def run(model, n_tta, scales="1"):
    os.environ["DEPTHWIZARD_SCALES"] = scales
    t0 = time.time()
    p = np.stack([model.predict(x, n_tta=n_tta)[0] for x in rgb])
    return p, time.time() - t0

results, preds = {}, {}
for name in ("v5-small", "v3a-base"):
    m = HeightModel(name, device="cpu", threads=8)
    for n_tta, scales in ((1, "1"), (4, "1"), (8, "1"), (4, "0.8,1,1.25")):
        key = f"{name} tta{n_tta} scales{scales}"
        p, sec = run(m, n_tta, scales)
        preds[key] = p
        results[key] = dict(**score(p), seconds=round(sec, 1))
        print(key, results[key], flush=True)
ens = (preds["v3a-base tta4 scales1"] + preds["v5-small tta4 scales1"]) / 2
results["ensemble v3a-base+v5-small tta4"] = score(ens); print("ensemble tta4", results["ensemble v3a-base+v5-small tta4"])
json.dump(results, open(sys.argv[1] if len(sys.argv) > 1 else "tta_results.json", "w"), indent=1)
