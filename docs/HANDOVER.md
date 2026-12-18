# DepthWizard — handover

SIH 2026 · PS **SIH26175** (ISRO / SAC): single-view optical RGB image → DSM → interactive 3D flythrough.

This package contains the whole working project: source, documentation, the trained models, sample inputs and
two ready-made 3D scenes. Everything in it was built and measured by us; every number in the docs comes from a
result file produced by a script in this repo.

## 1. Run it in five minutes

```bash
cd depth-wizard
python -m venv .venv && source .venv/bin/activate        # Python 3.10+
pip install -e ".[onnx]"
(cd web && npm ci && npm run build)                      # skip if depthwizard/static/ already exists
depthwizard serve --data runs --weights v3a-small
```

Then open http://127.0.0.1:8000. `weights/` and `runs/` are in the handover zip but not in git; from a git clone,
registered weights download from the GitHub release on first use (once it is published) or can be copied into
`weights/` by hand. `docker compose up --build` does all of this in a container.

Two scenes are included in the zip so the viewer has something to show immediately:
`bench_sf_downtown` (prediction vs LiDAR, with the accuracy panel and swipe) and `gamus_NYC_01639`.

**Make your own scenes from the included inputs** (each takes ~1–3 min on a laptop CPU):

```bash
# India, Maxar 0.37 m — the showcase scene (hill town in Sikkim). The 98 MB image is in the zip but not in git;
# from a clone, fetch it first (it lands in runs/demos/india/; use that path below):
#   python bench/fetch_maxar.py --name sikkim_a --bbox 88.365 27.163 88.385 27.18
python -m depthwizard process demos/india/sikkim_a_maxar_rgb.tif -o runs/scenes/india_sikkim_town --weights weights/v3a_base.pt
# a GAMUS test tile as a PNG upload (relative DSM) scored against its LiDAR reference
python -m depthwizard process demos/gamus/DC_03_26.png -o runs/scenes/gamus_DC_03_26 \
    --reference demos/gamus/DC_03_26_lidar_agl.tif --gsd 0.33 --weights weights/v3a_small.pt
```

Or just drag any GeoTIFF/PNG onto the 3D view in the browser.

## 2. What's in the box

| Path | What |
|---|---|
| `depthwizard/` | Python package: FastAPI server, image→DSM pipeline, model inference, terrain fetch, scene export |
| `web/` | Three.js viewer source (already built into `depthwizard/static/`) |
| `bench/` | LiDAR benchmark: site fetcher, scorer, report generator, robustness test, Maxar/Sentinel-2 fetchers |
| `kaggle/` | Every data-prep / training / evaluation kernel we ran (these run on Kaggle, not locally) |
| `tests/` | Fast tests (`python -m pytest tests`) |
| `docs/` | APPROACH (why), RESULTS (measured numbers), PS checklist, this handover, `data/` = raw result JSON |
| `weights/` | `v3a_base.pt` (best accuracy) and `v3a_small.pt` (≈4× faster on CPU, best on rural land) |
| `demos/` | Sample inputs: 6 GAMUS test tiles + their LiDAR references, India Sentinel-2, India Maxar 0.37 m |
| `runs/scenes/` | Two pre-built 3D scenes |

## 3. How it works (one paragraph)

A single overhead image shows *what stands above the ground* but says little about absolute terrain height, so
we split the problem: **DSM = bare-earth terrain (30 m FABDEM, fetched for the image footprint) + above-ground
height (a fine-tuned Depth Anything V2, predicted from the image)**. A GeoTIFF therefore yields an absolute DSM
in metres; a PNG/JPG yields a relative DSM, clearly labelled. Each prediction also produces an uncertainty map
(spread over 8 flipped/rotated passes), which we measured to track the real error (Spearman 0.78).
Details and evidence: [APPROACH.md](APPROACH.md).

## 4. Where we stand (measured, on data no model trained on)

- **GAMUS test split (2,861 tiles):** RMSE **3.76 m**, MAE **1.68 m**, correlation **0.864**.
  Baselines on the same tiles: zero-shot Depth Anything + scale fit 7.29 m; predict-0 8.62 m.
- **Full pipeline vs USGS 3DEP LiDAR, 8 sites:** mean RMSE **14.53 m** vs 17.70 m (Copernicus 30 m) and
  21.45 m (FABDEM 30 m). We win in cities (23.8 vs 38.3), match on hills, lose on dense forest and flat farmland.
- **Held-out downtowns (Dallas, Charlotte):** 8.77 m, down from 12.16 m once real downtown tiles were added;
  skyscraper bias more than halved (−38.7 → −16.1 m).
- **Coarse imagery:** at 2 m-equivalent resolution RMSE stays ~6.2 m thanks to the blur augmentation; without it
  the same model collapses to 12.0 m. This matters because ISRO's evaluation imagery is likely 0.3–1.6 m.

Full tables, per-site and per-terrain: [RESULTS.md](RESULTS.md).

## 5. Known weaknesses (please don't oversell these in the deck)

1. **Tall structures.** Above 40 m the model still under-predicts by ~16 m. GAMUS has almost no skyscrapers;
   adding downtown tiles helped a lot but did not solve it.
2. **Dense forest canopy.** A radar DEM (Copernicus) still beats us there (7.8 vs 14.9 m).
3. **All training labels are from the USA, France and Switzerland.** No open LiDAR over India was found, so the
   Sikkim demo has no ground truth.
4. **Off-nadir lean.** Tall buildings lean in the imagery; heights land where the roof appears, not the footprint.

## 6. What needs fixing (open issues, in priority order)

Fixed by December 2026: the `naip_urban` 403 errors (storage token refreshed every 40 min), the `world`
extras loader (used by `v5-small`), the v4 retrain (run as `v5-small`, measured in [MODEL_CARD.md](MODEL_CARD.md)),
weight auto-download (registry in `depthwizard/weights.py`), and `tall_cap` / `oversample_tall` being silently
ignored under `strat_sampling` + `charb_curriculum` (why the v7 run equalled v5).

1. **Weights release is published** (`weights-v2`, 18 Dec 2026): `v12_base.pt` (default), `v10_base.pt`,
   `v9_base.pt`, `v8_base.pt`, `v3a_base.pt`, `v5_small.pt`, `v3a_small.pt`. `weights-v1` (13 Dec 2026) is
   kept for older checkouts. A new checkpoint needs a registry entry with its SHA-256 and the file attached to a
   release; bump the tag and `RELEASE_URL` rather than replacing assets in an existing release.
   **US downtowns are the one test set above the project's 2 m MAE target** (`v12-base` 3.32 m). Measure with
   `area_mae` from `bench/eval_heldout.py`, which counts each piece of ground once, on all five test sets.
2. **Find the two-GPU host-RAM leak.** With `multi_gpu` on, available RAM falls about 1.8 GB per epoch on a
   Kaggle T4 x2 machine while the process's resident memory barely grows, so look at CUDA/driver or pinned host
   memory, not the Python heap. `R["mem"]` in `results.json` logs RAM every 250 steps, and the run falls back
   to one GPU below 3 GB available (v9 did so in epoch 5 and finished). Scoring: v9 was adopted by the rule
   "beat the current default on GAMUS test, the held-out sets and the LiDAR benchmark"; apply the same rule
   (with `bench/eval_heldout.py --resume` and `bench/evaluate.py`) to any later run.
3. **Run `v5-small` on the LiDAR benchmark** (`kaggle/bench_run`); it has only been scored on test tiles.
4. **Multi-scale inference made things slightly worse** on 16 GAMUS test tiles (RMSE 5.44 → 5.47 m with
   `v3a-base`, 3× the time; `docs/data/inference_options.json`). It stays off; the LiDAR benchmark has not been run.
5. **The bundled scenes were built with `v3a_base`.** If the model changes, rebuild every scene
   (`kaggle/scenes_run` does it on Kaggle in ~20 min) or the viewer will show stale accuracy numbers.
6. **The viewer has no automated tests.** `tests/` covers the Python side (tiling, GCP fit, pipeline, API,
   weights registry, ONNX export); the Three.js front end has been checked by hand.
7. **Two benchmark sites are excluded automatically** because their reference LiDAR is broken (Boulder: elevations
   off by ~1,900 m; Nebraska: surface 7 m above its own bare earth). That is correct behaviour, but it means the
   benchmark is 8 sites, not 10 — worth stating in the deck.

### Data gotchas already hit (don't re-learn these the hard way)

- **`data.geopf.fr` (France) needs easting-first bounding boxes** for EPSG:2154 even in WMS 1.3.0; the documented
  axis order returns empty tiles with HTTP 200.
- **Dutch AHN is unusable as-is**: its bare-earth layer is nodata under buildings and dense canopy, so
  `DSM − DTM` silently deletes exactly the tall structures we want to learn.
- **Some 3DEP DSM products under-record canopy and roof tops** (7–16 m below bare-earth + height-above-ground).
  Our reference rule handles it; an independent 1 m canopy map confirmed which side was right.
- **Pre-2010 LiDAR is often in feet** (Tampa's labels were 3.3× too tall). `naip_urban` now detects and converts,
  but always sanity-check a new city's tallest building against reality.
- **`naip_urban` used to sample the wrong place.** It took the first LiDAR tile the search returned and clamped
  random windows to its edge, so a city whose downtown sat in another tile got one edge strip (or open water)
  over and over: Milwaukee's 110 windows were nearly all Lake Michigan, and Dallas sampled a tile next to
  downtown. Fixed in 2.0.0: windows are drawn over the whole city box and read from the tile that contains
  them. Tampa (vertical feet near sea level, undetectable by the FABDEM ratio) and San Diego (DSM and DTM
  disagree) were replaced, and a city is dropped if its labels are flat or its terrain mostly fails the FABDEM check.
- **Rebuilding a dataset used to reshuffle its split.** The rural, France/Switzerland and New Zealand sets
  shuffled whatever list of regions a build found, so test regions of a new build could be training regions of an
  old model (50 of 267 rural test tiles were in `v3a-base`'s training set). Splits are now a hash of the region id.
  When comparing a model with one trained on an older build, score both only on test regions neither saw:
  `docs/data/naip_meta.json` is `v3a-base`'s rural build; `v5-small`'s builds are not kept, so its rural and
  France/Switzerland scores on rebuilt sets may be too good. The downtown split is by city name and was always stable.

## 7. What to do after that (ranked by expected gain)

1. **More tall-building data.** LINZ New Zealand is now in (`kaggle/linz_prep`). England (Environment Agency) has
   good tall labels but no open imagery, so it can only supply labels.
2. **Feed the coarse DEM into the network** (Copernicus − FABDEM as an extra input channel, Prompt2DEM style):
   the most promising fix for forest, where the image alone is ambiguous.
3. **Edge sharpening.** A guided filter and a zero-height rule were tried and removed in 2.0.0: on 16 GAMUS test
   tiles both made RMSE and MAE worse. A learned refinement head would need its own measured gain.

## 8. Rules we kept (worth keeping)

- **Only measured numbers.** Nothing is quoted unless a script in this repo produced it; `bench/report.py`
  regenerates `RESULTS.md` from the raw JSON in `docs/data/`.
- **Splits are by place, never by tile.** Whole regions/cities are held out, because neighbouring tiles share
  buildings; GAMUS's own test tiles are adjacent to its training tiles, which is why we built our own benchmark.
- **Check the reference before trusting a score.** Three LiDAR tiles in Microsoft's catalogue were wrong (one by
  1,900 m) and one product under-records tree tops; both would have silently corrupted our results.
- **Look at the pictures, not only the metrics.** The warehouse roofs the old model flattened to 0 m were obvious
  in a montage and invisible in the averages.
