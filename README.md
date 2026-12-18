# DepthWizard

One overhead RGB image in, a metric Digital Surface Model (DSM) and an interactive 3D scene out.
Built for Smart India Hackathon 2026, problem statement SIH26175 (ISRO / SAC).

```
DSM = bare-earth terrain (FABDEM v1.2 30 m, Copernicus GLO-30 fallback, or your own DEM)
    + height above ground (fine-tuned Depth Anything V2, predicted per pixel from the image)
```

- **GeoTIFF in, absolute DSM out**, in metres, in a metric CRS. A PNG or JPG gives a DSM relative to local ground,
  and the report and viewer label it as relative.
- **Uncertainty per pixel**: the spread of up to 8 flipped and rotated predictions. On GAMUS test tiles its rank
  correlation with the real error is 0.77–0.79 (Spearman).
- **Optional corrections**: ground-control points (plane or offset fit to the terrain), a user DEM for offline
  use, and an experimental roof-flattening step using OpenStreetMap building footprints.
- **3D viewer** (Three.js): the image draped on the height mesh, orbit and fly modes, height and slope probe,
  height profiles, swipe comparison against a reference DSM with an error histogram, and GeoTIFF downloads.
- **Deployable**: a FastAPI service with a job queue, upload validation and size limits, a Docker image, a CLI,
  ONNX export with an ONNX Runtime backend, and checkpoints verified by SHA-256.

Why it is built this way: [docs/APPROACH.md](docs/APPROACH.md). Model accuracy and limits:
[docs/MODEL_CARD.md](docs/MODEL_CARD.md). Full result tables for the earlier runs: [docs/RESULTS.md](docs/RESULTS.md);
the raw result files are in `docs/data/`.

## Quickstart

### pip

Python 3.10 or newer, and Node 18 or newer for the one-time viewer build.

```bash
pip install -e ".[onnx]"                      # or: pip install -e .   (torch backend only)
(cd web && npm ci && npm run build)           # builds the viewer into depthwizard/static/
depthwizard weights list                      # registered checkpoints; * marks the default
depthwizard serve                             # http://127.0.0.1:8000
```

Without the viewer build the API still works; the web page answers 503 until it is built. The `process`
command does not need it.

### Docker

```bash
docker compose up --build           # http://localhost:8000
```

The image builds the viewer, installs CPU PyTorch and runs as a non-root user. Scenes and uploads persist in the
`/data` volume and downloaded weights in `/models`.

### Command line

```bash
depthwizard process scene.tif -o out/                          # absolute DSM, nDSM, DTM, uncertainty, slope
depthwizard process image.png -o out/ --gsd 0.5                # relative DSM from a plain image
depthwizard process scene.tif -o out/ --reference lidar.tif    # also scores against a reference DSM
depthwizard process scene.tif -o out/ --gcps gcps.csv          # terrain correction from points x,y,z
depthwizard process scene.tif -o out/ --dem my_dem.tif         # your own terrain, no network needed
depthwizard export-onnx --weights v3a-base -o model.onnx       # then --weights model.onnx anywhere
```

Each run writes `dsm.tif`, `ndsm.tif`, `dtm.tif`, `conf.tif` (uncertainty, ± m), `slope.tif`, `report.json`
(inputs, model, timings, and scores when a reference is given) and a viewer scene (`scene.json`, height layers,
`texture.jpg`).

## Models

| Name | Backbone | Size | GAMUS test RMSE / MAE / r | US LiDAR benchmark, mean RMSE | Licence of the weights |
|---|---|---|---|---|---|
| `v12-base` (default) | Depth Anything V2 Base, 1036 px input | 195 MB | 3.54 m / 1.54 m / 0.880 | not run | CC-BY-NC-4.0 |
| `v10-base` | Depth Anything V2 Base | 195 MB | 3.66 m / 1.64 m / 0.871 | 11.76 m | CC-BY-NC-4.0 |
| `v9-base` | Depth Anything V2 Base | 195 MB | 3.69 m / 1.64 m / 0.868 | 12.01 m | CC-BY-NC-4.0 |
| `v8-base` | Depth Anything V2 Base | 195 MB | 3.78 m / 1.71 m | 11.82 m | CC-BY-NC-4.0 |
| `v3a-base` | Depth Anything V2 Base | 195 MB | 3.76 m / 1.68 m / 0.864 | 12.61 m | CC-BY-NC-4.0 |
| `v5-small` | Depth Anything V2 Small | 50 MB | 3.95 m / 1.77 m / 0.848 | not run | Apache-2.0 |
| `v3a-small` | Depth Anything V2 Small | 50 MB | 4.06 m / 1.89 m / 0.838 | not run | Apache-2.0 |

GAMUS numbers are pooled over all 2,861 test tiles, one view per tile. The benchmark is the full pipeline
(terrain + model) against USGS 3DEP LiDAR at 10 sites at least 74 km from any training data, run in December 2026
with the newest NAIP photo at each site; on the same sites Copernicus GLO-30 alone scores 15.98 m and FABDEM alone
19.08 m. The benchmark now uses the NAIP photo closest in year to each site's LiDAR (see CHANGELOG); on that
version `v10-base` scores 12.51 m and `v9-base` 12.68 m.

`v12-base` is the most accurate model on every held-out test set (MAE in metres, one view per tile):

| Test set | `v9-base` | `v12-base` |
|---|---|---|
| GAMUS (DC, New York, Philadelphia) | 1.64 | 1.54 |
| US rural and forest | 0.99 | 0.93 |
| France + Switzerland | 1.99 | 1.89 |
| New Zealand cities, each ground cell counted once | 1.46 | 1.35 |
| US downtowns (Dallas, Charlotte) | 3.52 | 3.32 |

Apart from New Zealand, the `v12-base` column comes from the training kernel's own test pass and the `v9-base`
column from `bench/eval_heldout.py`; on `v10-base` the two scorers agree within 0.04 m. The New Zealand test
windows overlap, so that row counts each ground cell once (`area_mae`; details in `docs/MODEL_CARD.md`).

Downtowns are still the weak spot: a single overhead photo does not show how tall a tower is, and every model
puts buildings above 40 m about 12–22 m too low. `v12-base` feeds tiles to the network at 1036 px instead of
518 px, so it is about 2.4× slower than `v10-base` on CPU (one 512 px tile, 4 views: 360 s against 149 s for
`v9-base`, which runs at the same 518 px as `v10-base`; both timed while another job shared the CPU). Use
`--weights v10-base` when speed matters. Small models run about 4× faster than Base on CPU.

Pick a model with `--weights NAME`, `DEPTHWIZARD_MODEL=NAME`, or a path to any `.pt` / `.onnx` file. A
comma-separated list (`--weights v3a-base,v3a-small`) averages the models. Registered checkpoints are looked up in
`weights/`, then in `~/.cache/depthwizard/`, then downloaded from the GitHub release named in
`DEPTHWIZARD_RELEASE_URL`. A download is kept only if its SHA-256 matches the registry. If the release is not
reachable, put the checkpoint files (names in `depthwizard/weights.py`) in `weights/`, or in the `/models` volume
for Docker.

The Base backbone is licensed for non-commercial use only. For commercial use pick a Small model, and replace
FABDEM (also non-commercial) with Copernicus GLO-30 or your own DEM via `--dem`.

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | liveness probe |
| `GET /api/version` | package version and default model |
| `GET /api/models` | registered checkpoints |
| `GET /api/scenes` | finished scenes |
| `POST /api/jobs` | multipart form: `image` (required; .tif/.tiff/.png/.jpg/.jpeg), `reference`, `dem` (.tif), `gcps` (.csv/.txt), `gsd`, `osm_footprints` |
| `GET /api/jobs`, `GET /api/jobs/{id}` | job state and progress messages |
| `GET /scenes/{id}/...` | scene files for the viewer |

Jobs run one at a time on a background worker. Bad file types get 415, oversized uploads 413, and an out-of-range
`gsd` 422.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `DEPTHWIZARD_MODEL` | `v12-base` | default registered checkpoint |
| `DEPTHWIZARD_WEIGHTS` | | checkpoint name(s) or path(s); overrides the model |
| `DEPTHWIZARD_DEVICE` | `cuda` if available | `cpu` or `cuda` |
| `DEPTHWIZARD_THREADS` | 4 | CPU threads for inference |
| `DEPTHWIZARD_DATA` | `depthwizard_data` | scenes and uploads folder |
| `DEPTHWIZARD_HOST`, `DEPTHWIZARD_PORT` | `127.0.0.1`, 8000 | server bind address |
| `DEPTHWIZARD_MAX_UPLOAD_MB` | 2048 | per-file upload limit |
| `DEPTHWIZARD_MAX_PIXELS` | 36e6 | working-grid cap; larger scenes are processed at a coarser pixel size |
| `DEPTHWIZARD_CORS_ORIGINS` | | comma-separated origins allowed to call the API from a browser |
| `DEPTHWIZARD_CACHE` | `~/.cache/depthwizard` | downloaded checkpoints |
| `DEPTHWIZARD_RELEASE_URL` | this repo's `weights-v2` release | where checkpoints are downloaded from |
| `DEPTHWIZARD_SCALES` | `1` | multi-scale inference, e.g. `0.8,1,1.25`; slightly worse on 16 test tiles, so off |

## Training and evaluation

Training runs as Kaggle kernels; nothing here needs a local GPU. All kernels must belong to one Kaggle account,
because a private kernel's output can only be read by its owner.

```bash
python kaggle/set_owner.py <your-kaggle-username>      # retarget every kernel-metadata.json
kaggle kernels push -p kaggle/gamus_prep               # also naip_prep, naip_urban, world_prep, linz_prep (CPU)
python kaggle/train/make_kernels.py v8_base model=Base extras=naip,urban,world,linz \
    strat_sampling=True loss_mode=charb_curriculum degrade=True charb_tall_cap=3.0 ema=0.999 \
    bs=4 accum=2 --owner <your-kaggle-username>        # writes and pushes a GPU training kernel
```

Add `smoke=True` for a few-minute end-to-end check before a full run. The recipe: Depth Anything V2 regressing
metres directly, a SiLog-to-Charbonnier curriculum loss with a gradient term, sampling stratified by height class,
blur and noise augmentation that simulates coarser satellite imagery, and splits by place (whole cities or 2 km
blocks), never by tile. `kaggle/eval` and `kaggle/bench_run` score a checkpoint on the test splits and the LiDAR
benchmark; `bench/report.py` regenerates `docs/RESULTS.md` from the result files.

## Development

```bash
pip install -e ".[dev,onnx]"
ruff check .
pytest -q
```

CI (`.github/workflows/ci.yml`) runs lint and tests, builds the viewer and builds the Docker image.

| Path | Contents |
|---|---|
| `depthwizard/` | package: CLI, server, pipeline, model and ONNX backend, terrain fetch, scene export, weight registry |
| `web/` | viewer source (Vite + Three.js), built into `depthwizard/static/` |
| `kaggle/` | data preparation, training and evaluation kernels |
| `bench/` | LiDAR benchmark: site fetcher, scorer, robustness test, report generator |
| `tests/` | unit and API tests |
| `docs/` | approach, results with their source JSON, model card, handover notes |
| `demos/` | sample inputs: GAMUS test tiles with LiDAR references, Indian Sentinel-2 scenes |

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| GAMUS (HF `earthflow/GAMUS`) | main training and test set | CC-BY-4.0 |
| NAIP imagery + USGS 3DEP LiDAR (Microsoft Planetary Computer) | rural and downtown US training tiles, benchmark | public domain |
| IGN France and swisstopo open data | non-US training tiles | Etalab Open Licence 2.0 / swisstopo OGD |
| LINZ LiDAR DSM/DEM and urban aerial photos | New Zealand city tiles with tall buildings | CC BY 4.0 ("Sourced from LINZ") |
| FABDEM v1.2 | default terrain | CC BY-NC-SA 4.0 (non-commercial) |
| Copernicus DEM GLO-30 | terrain fallback | Copernicus DEM licence (free, attribution) |
| Depth Anything V2 | backbone | Small: Apache-2.0; Base: CC-BY-NC-4.0 |
| OpenStreetMap (optional roof flattening) | building footprints | ODbL |

No licence file is included yet for this repository's own code; choose one before redistributing.
