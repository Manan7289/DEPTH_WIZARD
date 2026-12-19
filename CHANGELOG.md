# Changelog

## 2.1.0 (December 2026)

### Changed
- The default model is `v12-base`. It is `v10-base` trained further with the network input doubled to 1036 px,
  and it is the most accurate model on every held-out test set (MAE, one view per tile; `v9-base` in brackets):
  GAMUS 1.54 (1.64), US rural/forest 0.93 (0.99), France + Switzerland 1.89 (1.99), New Zealand 2.20 (2.37),
  US downtowns 3.32 (3.52) m. It runs about 2.4× slower than `v10-base` on CPU. It has not been run on the LiDAR
  benchmark yet.
- Weights now download from the `weights-v2` release, which holds every registered checkpoint.
- The LiDAR benchmark uses the NAIP photo closest in year to each site's LiDAR instead of the newest one
  (`bench/rematch_naip.py`, run by `bench/fetch_all.py` after each fetch). Year gaps fell from 3–13 to 0–2.
  The mean score barely moved and moved up (`v10-base` 11.76 → 12.51 m, `v9-base` 12.01 → 12.68 m): two sites
  improved a lot and four got worse, so the old date gaps were not the main source of error.

### Added
- `v10-base` (`v9-base` plus the `urban2` and `frcity` training sets; beats `v9-base` on every test set and on
  the LiDAR benchmark at the normal 518 px input) and `v12-base` in the registry.
- `bench/eval_heldout.py` reports `area_mae`, which counts each 5.3 m ground cell once however many test tiles
  cover it. The New Zealand test windows overlap (357 tiles cover 19.0 of 40.8 km² sampled), so the pixel MAE
  counted Auckland's CBD about six times over: `v12-base` scores 2.20 m by pixel and 1.35 m by area there. The
  other sets barely change (US downtowns 3.45 → 3.51 m for `v10-base`). `--from-preds` rescores saved predictions
  without running the model.
- `bench/edge_vs_interior.py` splits held-out error into pixels next to a height step and interior pixels.
- Training options: `strat_share` (height-class sampling shares), `select_on="tall"` (keep the epoch with the
  lowest error on pixels of 20 m and up), `save_every_epoch`, and `grad_ckpt` (gradient checkpointing, so a
  1036 px input fits on a T4). Prediction batch size scales with the input size.

### Tried and not adopted
- A tall-building specialist (`v11_tall`, sampling mostly tall tiles and selected on tall-pixel error) to pair
  with a general model. It was worse than `v10-base` on all five test sets and only slightly better on 20–40 m
  pixels, so no blend was built.
- Coarse elevation (Copernicus minus FABDEM), OpenStreetMap building heights and GlobalBuildingAtlas LoD1 heights
  as extra information for downtowns, checked offline against `v10-base`'s errors. None helped: the coarse
  elevation residual had zero correlation with the downtown error, and the OSM and GlobalBuildingAtlas heights
  were less accurate than the model on the pixels they cover.
- Edge clean-up after prediction for downtowns. On `v12-base`, 41 % of the downtown error lies within one pixel of a
  height step of 2 m or more (`bench/edge_vs_interior.py`), so guided filtering on the photo, Gaussian and median
  smoothing and snapping edge pixels to the local minimum or maximum were tuned on the Nashville and St Louis
  validation tiles. None lowered the error: the best (a 5 px median) moved validation MAE by 0.003 m. Averaging
  `v10-base` and `v12-base` was also worse than `v12-base` alone (downtown area MAE 3.40 vs 3.38 m).

## 2.0.0 (December 2026)

### Added
- `depthwizard` CLI with `serve`, `process`, `export-onnx` and `weights list|download` subcommands. The old
  `python -m depthwizard --data ... --weights ...` form still works.
- Weight registry (`depthwizard/weights.py`): models are chosen by name (`v3a-base`, `v5-small`, `v3a-small`),
  looked up locally, or downloaded from a GitHub release and kept only if the SHA-256 matches.
- ONNX export and an ONNX Runtime inference backend (`--weights model.onnx`). On a GAMUS test tile the ONNX
  output differs from PyTorch by at most 0.09 m (mean 0.003 m).
- Docker image (non-root, health check, `/data` and `/models` volumes), `docker-compose.yml`, and GitHub Actions
  CI for lint, tests, viewer build and Docker build.
- HTTP API: `/api/health`, `/api/version`, `/api/models`, job listing, upload type whitelist (415), streamed size
  limit (413), `gsd` range check (422), a bounded job history, optional CORS.
- `v5-small` checkpoint: Small backbone trained with France and Switzerland tiles; see `docs/MODEL_CARD.md`.
- New Zealand training set from LINZ open data (`kaggle/linz_prep`): Auckland, Wellington and Christchurch, with
  a share of windows inside each CBD for tall buildings. CC BY 4.0. The December 2026 build has 2,300 windows
  (1,566 train, 159 val, 357 test); 218 val/test windows that overlapped another split were dropped.
- `kaggle/test_export` and `bench/eval_heldout.py`: copy the held-out test splits off Kaggle and score any
  checkpoint on them through the app's own inference code.
- Two more training sets aimed at tall buildings, which every model underestimates: `urban2` (17 more US downtowns
  with 3DEP LiDAR, sampled around each centre, training only; `kaggle/naip_urban2`) and `frcity` (French city
  cores and business districts such as La Défense, Paris, Lyon and Marseille from IGN LiDAR HD, using the `world`
  set's 10 km blocks so no tile neighbours a `world` test tile; `kaggle/frcity_prep`). The existing sets and
  their test splits are unchanged. Most large-skyline US cities (Chicago, Seattle, Atlanta, Miami, Los Angeles,
  Minneapolis) have no 3DEP LiDAR on Planetary Computer.
- Training can start from an earlier run's checkpoint (`init_from`, with the loss curriculum skipped).
- Training uses every visible GPU (`multi_gpu`, on by default): each batch is split across them with DataParallel,
  and gradient accumulation is traded for the extra GPUs where it divides evenly (`bs=4 accum=2` runs as
  `bs=8 accum=1` on two), so the effective batch is unchanged. The v8 runs started before this change.
  On two T4s an epoch took 16.2 min instead of 23.3, but the first v9 run was killed for lack of host RAM
  during its fifth epoch, after an hour without progress. A full two-GPU run has therefore not completed yet. The
  script now builds the DataParallel wrapper once and only for training, caps glibc's malloc arenas at 2, loads
  the extra test sets only after training, logs host RAM (`R["mem"]`) every 250 steps, and falls back to one GPU
  if available RAM drops below 3 GB (`R["gpu_fallback"]`). In the second v9 run the leak was still there:
  available RAM fell from 8.2 to 2.8 GB over the first four epochs on two GPUs (about 1.8 GB per epoch), the
  fallback switched to one GPU early in epoch 5, and RAM then stayed flat at 2.6-2.8 GB for the remaining nine
  epochs. The run completed in 323 min. Two GPUs are therefore only useful for the first few epochs on a
  Kaggle T4 x2 machine until the leak is found. The process's own resident memory grew only from 26.1 to
  27.1 GB over those four epochs while available RAM fell by 5.4 GB, so most of the loss is outside the Python
  heap (likely CUDA driver or pinned host memory for the second GPU); the malloc arena cap does not address it.
- Training: EMA of weights (`ema`), tall-pixel weighting for the Charbonnier loss (`charb_tall_cap`), a `seed`
  option, and training data loaded into one preallocated array; repeated concatenation briefly held two copies.
- `kaggle/set_owner.py` to point every kernel at one Kaggle account.
- Experimental, opt-in roof flattening from OpenStreetMap footprints (`--osm-footprints`).
- Tests for the API, the weight registry, kernel generation and ONNX export; `docs/MODEL_CARD.md`.

### Changed
- The default model is `v9-base`: it beats the previous default `v3a-base` on GAMUS test (RMSE 3.69 vs 3.76 m),
  every held-out tile set except unseen rural tiles (level: MAE 0.97 m for both) and the 10-site LiDAR benchmark
  (12.01 vs 12.61 m). `v8-base` is also registered; it scores 11.82 m on that benchmark.
- The working grid is capped at 36 megapixels (`DEPTHWIZARD_MAX_PIXELS`); larger scenes are processed at a
  coarser pixel size instead of through a temporary memory-mapped file.
- `report.json` records the package version and the model used.

### Removed
- Guided-filter edge sharpening and the "zero-height" rule. On 16 GAMUS test tiles both raised the error
  (v4 model: RMSE 5.838 m raw, 5.872 m with the filter, 5.845 m with the rule).
- The ICESat-2 correction, which was a scaffold that did not change the output.
- The unused 4-channel / binned-height architecture, the broken `/reprocess` route, and scratch folders.

### Fixed
- Checkpoints trained on Kaggle's current image did not load in a local install: newer `transformers` releases
  renamed the DINOv2 attention weights (`q_proj`/`k_proj`/`v_proj`/`o_proj` instead of
  `attention.query`/`key`/`value` and `output.dense`). The app, `bench/robustness.py` and the Kaggle eval scripts
  now map between the two names in either direction (`tests/test_weights.py`).
- `naip_urban` clamped random windows to the edge of the first LiDAR tile found, so many "downtown" windows
  were repeats of one edge strip or of open water (Milwaukee, and Dallas in the test split). Windows are now
  spread over the city and read from the tile that contains them; Tampa and San Diego (bad surveys) are
  replaced by Memphis, Omaha, Buffalo, Birmingham, El Paso, Corpus Christi, Norfolk and Madison. Memphis,
  Birmingham, Norfolk and Salt Lake City returned no 3DEP data at their windows, so the December 2026 build has
  21 cities with 110 windows each (1,870 train, 220 val, 220 test).
- `naip_prep`, `world_prep` and `linz_prep` drew their train/val/test split by shuffling the list of regions a
  build happened to find, so a rebuild that found a different list moved regions between splits: 50 of the 267
  rural test tiles in the December 2026 build come from LiDAR tiles `v3a-base` trained on. The split now comes
  from a hash of each region's id and stays fixed across rebuilds. The December 2026 Kaggle builds, which v8
  trained on, predate this change.
- `make_kernels.py` wrote unquoted string overrides (`model=Base`), which killed the generated kernel with a
  SyntaxError. Overrides are now converted to Python literals and compiled before the kernel is pushed.
- `tall_cap` and `oversample_tall` were silently ignored when `strat_sampling` and `charb_curriculum` were on,
  which is why the v7 run equalled v5.
