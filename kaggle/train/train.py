# DepthWizard: fine-tune Depth Anything V2 to regress metric above-ground height (nDSM) on GAMUS.
# Runs on Kaggle GPU. Input: output of kernel shikkoustic/depthwizard-gamus-prep (512x512 tiles, ~0.66 m/px).
# Model selection uses the GAMUS val split only; the test split is evaluated once, at the end.
CFG = dict(name="small_main", model="Small", epochs=14, bs=8, accum=1, lr_enc=5e-6, lr_dec=5e-5,
           tall_weight=True, grad_loss=0.5, degrade=True, holdout_city=None, time_budget_h=10.5,
           n_tta_eval=800, zeroshot_baseline=True, smoke=False,
           in_size=518, tall_cap=3.0, oversample_tall=0.0, extra_naip=False,
           extras="", strat_sampling=False, loss_mode="l1", exclude_cities="tampa",
           charb_tall_cap=0.0, ema=0.0, seed=0, multi_gpu=True, init_from="",
           strat_share=None, select_on="rmse", save_every_epoch=False, grad_ckpt=False)
# exclude_cities: extra-dataset tiles from these cities are dropped (tampa: 2007 LiDAR in vertical feet, labels 3.3x
#   too tall; current naip_urban builds no longer include it, the default only protects older builds)
# extras: comma list of extra datasets mounted under /kaggle/input, each <name>_meta.json + <name>_rgb.npy + <name>_agl.npy
#   with a per-tile "split" list (train/val/test). e.g. "naip,urban,world,linz". extra_naip=True is an alias for "naip".
# strat_sampling: draw tiles by height class (CHMv2 recipe) instead of uniformly. oversample_tall > 0 multiplies on top.
# loss_mode: "l1" (weighted L1 + optional gradient loss) or "charb_curriculum" (SiLog -> Charbonnier + ramped gradient loss).
# charb_tall_cap: in charb_curriculum, weight the Charbonnier term by 1 + clamp(h / 10 m, 0, cap). 0 = off (v3a..v7
#   behaviour; tall_weight/tall_cap only ever applied to loss_mode "l1", which is why v7 reproduced v5 exactly).
# ema: exponential moving average of the weights (e.g. 0.999); the EMA copy is validated, selected and saved. 0 = off.
# init_from: slug of an earlier training kernel (e.g. "depthwizard-train-v9-base") whose best.pt is mounted as input;
#   training starts from those weights, with the loss curriculum already finished (pure Charbonnier from step 0).
# strat_share: with strat_sampling, the draw share of the 5 height classes (p95 edges 0/2/10/25/50 m); None = the
#   CHMv2 default [.10,.30,.30,.18,.12]. A tall specialist uses e.g. [.02,.08,.20,.35,.35].
# select_on: 'rmse' keeps the epoch with the lowest mean val RMSE over domains; 'tall' the lowest mean MAE on val
#   pixels at least 20 m tall (for a tall-building specialist that is blended with a general model).
# grad_ckpt: gradient checkpointing (recompute activations in backward) so large in_size (e.g. 1036) fits on a T4.
# save_every_epoch: also write ep<N>.pt each epoch, so the blend with another model can be fitted per epoch on val.
# multi_gpu: with 2+ GPUs (Kaggle "T4 x2") split every batch across them with DataParallel. Gradient accumulation is
#   traded for the extra GPUs where it divides evenly (bs=4 accum=2 runs as bs=8 accum=1), so bs x accum is unchanged.
#@CFG@

import os, json, time, math, random, glob, traceback, copy, gc, ctypes
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForDepthEstimation

T0 = time.time(); OUT = "/kaggle/working"; dev = "cuda"
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"]); random.seed(CFG["seed"])
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
try:  # DataParallel starts new threads on every forward; cap glibc's per-thread heaps so their memory is reused
    ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX = 2
except Exception:
    pass
def mem():
    """Host RAM in GB: this process's resident size and what the machine still has available (Linux /proc)."""
    out = {}
    for path, key, name in (("/proc/self/status", "VmRSS", "rss_gb"), ("/proc/meminfo", "MemAvailable", "avail_gb")):
        try:
            out[name] = round(int(next(ln for ln in open(path) if ln.startswith(key)).split()[1]) / 2**20, 2)
        except Exception:
            out[name] = float("nan")
    return out
MEM_FLOOR_GB = 3.0  # below this much available RAM, stop using the second GPU (v9 v1 was OOM-killed in epoch 5)
R = dict(cfg=dict(CFG), gpu=torch.cuda.get_device_name(0))
NGPU = torch.cuda.device_count() if CFG["multi_gpu"] else 1
if NGPU > 1 and CFG["accum"] % NGPU == 0:
    CFG["bs"] *= NGPU; CFG["accum"] //= NGPU
R["gpus"] = dict(visible=torch.cuda.device_count(), used=NGPU, bs=CFG["bs"], accum=CFG["accum"])
log("GPUs", R["gpus"], torch.cuda.get_device_name(0))
def save(): json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

# ---------------- data ----------------
meta_path = (glob.glob("/kaggle/input/**/meta.json", recursive=True) + glob.glob("/tmp/gamus_prep/meta.json"))[0]
D = os.path.dirname(meta_path); META = json.load(open(meta_path)); log("data dir", D)
def load(split, cities=None, exclude=None, ram=True):
    m = META["splits"][split]
    keep = [k for k, (i, ok) in enumerate(zip(m["ids"], m["ok"])) if ok
            and (cities is None or i.split("_")[0] in cities) and (exclude is None or i.split("_")[0] != exclude)]
    X = np.load(f"{D}/{split}_rgb.npy", mmap_mode="r"); Y = np.load(f"{D}/{split}_agl.npy", mmap_mode="r")
    C = np.load(f"{D}/{split}_cls.npy", mmap_mode="r") if os.path.exists(f"{D}/{split}_cls.npy") else None
    ids = [m["ids"][k] for k in keep]
    if ram:
        return ids, np.ascontiguousarray(X[keep]), np.ascontiguousarray(Y[keep]), (np.ascontiguousarray(C[keep]) if C is not None else None)
    return ids, X, Y, C, keep

hc = CFG["holdout_city"]
va_ids, Xva, Yva, _ = load("val", exclude=hc)
if CFG["smoke"]:  # quick end-to-end check of the whole script on a few tiles
    va_ids, Xva, Yva = va_ids[:32], Xva[:32], Yva[:32]
# Training pool = GAMUS train + every extra dataset's train split. Index everything first, then fill ONE
# preallocated array: concatenating ~10 GB arrays dataset by dataset doubled peak RAM and limited how much
# extra data fit in a Kaggle session.
_, Xg, Yg, _, keep_g = load("train", exclude=hc, ram=False)
tr_ids = [META["splits"]["train"]["ids"][k] for k in keep_g]
if CFG["smoke"]:
    keep_g, tr_ids = keep_g[:64], tr_ids[:64]
sources = [(Xg, Yg, np.asarray(keep_g))]
EXTRA_VAL, EXTRA_TEST = {}, {}
_extras = [e for e in CFG["extras"].split(",") if e] + (["naip"] if CFG["extra_naip"] and "naip" not in CFG["extras"] else [])
for name in _extras:
    mp = glob.glob(f"/kaggle/input/**/{name}_meta.json", recursive=True)[0]; ED = os.path.dirname(mp)
    EM = json.load(open(mp)); sp = np.array(EM["split"], dtype=object)
    bad = {c for c in CFG["exclude_cities"].split(",") if c}
    for i, t in enumerate(EM.get("tiles", [])):
        if t.get("city") in bad: sp[i] = "excluded"
    Xe = np.load(f"{ED}/{name}_rgb.npy", mmap_mode="r"); Ye = np.load(f"{ED}/{name}_agl.npy", mmap_mode="r")
    itr, iva, ite = [np.flatnonzero(sp == k) for k in ("train", "val", "test")]
    if CFG["smoke"]: itr, iva, ite = itr[:16], iva[:8], ite[:8]
    sources.append((Xe, Ye, itr))
    tr_ids = tr_ids + [f"{name.upper()}_{i}" for i in itr]
    if len(iva): EXTRA_VAL[name] = (np.asarray(Xe[iva]), np.asarray(Ye[iva]))
    if len(ite): EXTRA_TEST[name] = (Xe, Ye, ite)  # read from the memmap after training: ~1.3 GB less RAM in the loop
    R[f"extra_{name}"] = dict(train_tiles=len(itr), val_tiles=len(iva), test_tiles=len(ite))
_n = sum(len(ix) for _, _, ix in sources)
Xtr = np.empty((_n,) + Xg.shape[1:], np.uint8); Ytr = np.empty((_n,) + Yg.shape[1:], Yg.dtype)
_o = 0
for Xs, Ys, ix in sources:
    for k in range(0, len(ix), 256):  # chunked copy keeps the memmap read-ahead bounded
        c = ix[k:k + 256]; Xtr[_o:_o + len(c)] = Xs[c]; Ytr[_o:_o + len(c)] = Ys[c]; _o += len(c)
del sources, Xg, Yg
R["n_train"], R["n_val"] = len(tr_ids), len(va_ids)
R["train_cities"] = sorted({i.split("_")[0] for i in tr_ids}); log("train", Xtr.shape, "val", Xva.shape, R["train_cities"]); save()

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
IN = CFG["in_size"]  # multiple of 14 (ViT patch): 518 = 37x37 tokens, 770 = 55x55

def to_input(x):  # uint8 NHWC tensor on GPU -> normalized NCHW 518
    x = x.permute(0, 3, 1, 2).float() / 255.
    x = F.interpolate(x, size=(IN, IN), mode="bilinear", align_corners=False, antialias=True)
    return (x - MEAN) / STD

def augment(x, y):
    """x uint8 NHWC, y float NHW (NaN = invalid), both on GPU. Returns augmented float NCHW in [0,1] and NHW target."""
    x = x.permute(0, 3, 1, 2).float() / 255.; y = y[:, None]
    B, _, S, _ = x.shape
    # random crop (zoom 1.0-1.28x) -> keeps metric heights, perturbs apparent GSD slightly
    cs = random.randint(400, S); oy, ox = random.randint(0, S - cs), random.randint(0, S - cs)
    x, y = x[..., oy:oy + cs, ox:ox + cs], y[..., oy:oy + cs, ox:ox + cs]
    x = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False); y = F.interpolate(y, size=(S, S), mode="nearest")
    # dihedral group: flips + 90-degree rotations
    k = random.randint(0, 3); x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if random.random() < .5: x, y = x.flip(3), y.flip(3)
    # resolution degradation: simulate coarser source imagery (e.g. 1-2 m pan-sharpened) on the same grid
    if CFG["degrade"] and random.random() < .5:
        f = random.uniform(1.3, 3.0); s2 = max(64, int(S / f))
        x = F.interpolate(F.interpolate(x, size=(s2, s2), mode="area"), size=(S, S), mode="bilinear", align_corners=False)
    # photometric: brightness, contrast, saturation, gamma, per-channel gain, noise
    b = 1 + (torch.rand(B, 1, 1, 1, device=dev) - .5) * .4; c = 1 + (torch.rand(B, 1, 1, 1, device=dev) - .5) * .4
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * c + m * b
    g = x.mean(1, keepdim=True); x = g + (x - g) * (1 + (torch.rand(B, 1, 1, 1, device=dev) - .5) * .6)
    x = x.clamp(1e-4, 1) ** (1 + (torch.rand(B, 1, 1, 1, device=dev) - .5) * .4)
    x = x * (1 + (torch.rand(B, 3, 1, 1, device=dev) - .5) * .1)
    x = (x + torch.randn_like(x) * random.uniform(0, .02)).clamp(0, 1)
    return x, y[:, 0]

def norm_in(x):  # float NCHW [0,1] -> model input
    x = F.interpolate(x, size=(IN, IN), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD

class _Depth(torch.nn.Module):  # DataParallel gathers tensors; the HF model returns a ModelOutput
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, pixel_values): return self.m(pixel_values=pixel_values).predicted_depth

DP = None  # one DataParallel wrapper, for the model being trained only (set before the training loop)

def forward(model, xin, size):
    # Only training batches are split across GPUs. Evaluation (EMA copy, best model, zero-shot baseline) runs on
    # one GPU at bs 16 as in the single-GPU runs, so no extra wrappers or threads exist outside the training loop.
    if DP is not None and model is DP.module.m and len(xin) > 1:
        p = DP(xin)[:, None]
    else:
        p = model(pixel_values=xin).predicted_depth[:, None]
    return F.interpolate(p, size=size, mode="bilinear", align_corners=False)[:, 0]

def grad_loss(p, y, valid, scales=4):
    tot = 0.
    for s in range(scales):
        if s:
            p = F.avg_pool2d(p[:, None], 2)[:, 0]; y = F.avg_pool2d(torch.nan_to_num(y)[:, None] * valid[:, None], 2)[:, 0]
            valid = F.avg_pool2d(valid[:, None].float(), 2)[:, 0] > 0.99
        d = torch.where(valid, p - torch.nan_to_num(y), torch.zeros_like(p))
        gx = (d[:, :, 1:] - d[:, :, :-1]).abs() * (valid[:, :, 1:] & valid[:, :, :-1])
        gy = (d[:, 1:] - d[:, :-1]).abs() * (valid[:, 1:] & valid[:, :-1])
        tot = tot + (gx.sum() + gy.sum()) / valid.sum().clamp(min=1)
    return tot / scales

STEP = [0]  # global optimisation step (for the loss curriculum)

def loss_fn(p, y):
    valid = torch.isfinite(y); yv = torch.nan_to_num(y)
    if CFG["loss_mode"] == "charb_curriculum":
        # CHMv2 recipe: start scale-invariant (SiLog in log(1+h)), move to Charbonnier over the first 30 % of
        # training, and ramp a small gradient term 0 -> 0.075 (SiLog alone biases large heights low)
        t = min(1.0, STEP[0] / max(1, 0.3 * total))
        vm = valid.float()
        lp, ly = torch.log1p(p.clamp(min=0)), torch.log1p(yv.clamp(min=0))
        d = (lp - ly) * vm; n = vm.sum().clamp(min=1)
        silog = torch.sqrt(((d ** 2).sum() / n - 0.85 * (d.sum() / n) ** 2).clamp(min=1e-8)) * 10
        wc = vm * (1 + (yv / 10).clamp(0, CFG["charb_tall_cap"])) if CFG["charb_tall_cap"] > 0 else vm
        charb = (torch.sqrt((p - yv) ** 2 + 1e-2) * wc).sum() / wc.sum().clamp(min=1)
        return (1 - t) * silog + t * charb + 0.075 * t * grad_loss(p, y, valid)
    w = (1 + (yv / 10).clamp(0, CFG["tall_cap"])) if CFG["tall_weight"] else torch.ones_like(yv)
    l1 = ((p - yv).abs() * w * valid).sum() / (w * valid).sum().clamp(min=1)
    return l1 + (CFG["grad_loss"] * grad_loss(p, y, valid) if CFG["grad_loss"] else 0.)

# ---------------- metrics ----------------
def predict(model, X, bs=None, tta=False):
    """X uint8 NHWC numpy. Returns predictions (N,512,512) float32 (and TTA std if tta)."""
    bs = bs or max(1, 16 * 518 ** 2 // IN ** 2)  # same tokens per batch at any input size
    model.eval(); P, Sd = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k in range(0, len(X), bs):
            x = torch.from_numpy(np.asarray(X[k:k + bs])).to(dev).permute(0, 3, 1, 2).float() / 255.
            S = x.shape[-1]
            if not tta:
                P.append(forward(model, norm_in(x), (S, S)).float().cpu().numpy()); continue
            outs = []
            for kk in range(4):
                for fl in (False, True):
                    xi = torch.rot90(x, kk, (2, 3)); xi = xi.flip(3) if fl else xi
                    o = forward(model, norm_in(xi), (S, S))
                    o = o.flip(2) if fl else o; outs.append(torch.rot90(o, -kk, (1, 2)).float())
            o = torch.stack(outs); P.append(o.mean(0).cpu().numpy()); Sd.append(o.std(0).cpu().numpy())
    return (np.concatenate(P), np.concatenate(Sd)) if tta else np.concatenate(P)

class Acc:
    """Streaming error statistics (float64 sums) so full-split metrics never copy the whole array."""
    def __init__(self): self.s = np.zeros(9)
    def add(self, p, g, m=None):
        v = np.isfinite(g) if m is None else (m & np.isfinite(g))
        if not v.any(): return
        p = p[v].astype(np.float64); g = g[v].astype(np.float64); e = p - g
        self.s += [v.sum(), (e * e).sum(), np.abs(e).sum(), e.sum(), p.sum(), g.sum(), (p * p).sum(), (g * g).sum(), (p * g).sum()]
    def result(self):
        n, se, ae, sb, sp, sg, spp, sgg, spg = self.s
        if n == 0: return None
        cov = spg / n - sp / n * sg / n; vp = spp / n - (sp / n) ** 2; vg = sgg / n - (sg / n) ** 2
        return dict(rmse=float(np.sqrt(se / n)), mae=float(ae / n), bias=float(sb / n),
                    corr=float(cov / np.sqrt(vp * vg)) if vp > 0 and vg > 0 else None, n_px=int(n))

def pooled(pred, gt, ch=64):
    a = Acc()
    for k in range(0, len(gt), ch): a.add(np.asarray(pred[k:k + ch], np.float32), np.asarray(gt[k:k + ch], np.float32))
    return a.result()

def per_tile(pred, gt):
    r = []
    for p, g in zip(pred, gt):
        v = np.isfinite(g)
        if v.sum() < 1000: continue
        e = p[v] - g[v]
        r.append((np.sqrt((e ** 2).mean()), np.abs(e).mean(), np.corrcoef(p[v], g[v])[0, 1] if g[v].std() > 0 and p[v].std() > 0 else np.nan))
    r = np.array(r); return dict(rmse=float(r[:, 0].mean()), mae=float(r[:, 1].mean()), corr=float(np.nanmean(r[:, 2])), n_tiles=len(r))

NAMES = {0: "others", 1: "ground", 2: "low_veg", 3: "building", 4: "water", 5: "road", 6: "tree"}
HBINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 1e4)]
def breakdown(pred, gt, cls, ids, ch=64):
    acc = {}
    cities = np.array([i.split("_")[0] for i in ids])
    for k in range(0, len(gt), ch):
        p, g = pred[k:k + ch], gt[k:k + ch]
        if cls is not None:
            c = cls[k:k + ch]
            for cv, n in NAMES.items(): acc.setdefault(("by_class", n), Acc()).add(p, g, c == cv)
        for lo, hi in HBINS: acc.setdefault(("by_height", f"{lo}-{hi if hi < 1e4 else 'inf'}m"), Acc()).add(p, g, (g >= lo) & (g < hi))
        for cc in set(cities[k:k + ch]): acc.setdefault(("by_city", cc), Acc()).add(p[cities[k:k + ch] == cc], g[cities[k:k + ch] == cc])
    out = {"by_class": {}, "by_city": {}, "by_height": {}}
    for (grp, key), a in acc.items():
        r = a.result()
        if r and r["n_px"] > 1000: out[grp][key] = r
    return out

# ---------------- model ----------------
model = AutoModelForDepthEstimation.from_pretrained(f"depth-anything/Depth-Anything-V2-{CFG['model']}-hf").to(dev)
if CFG["grad_ckpt"]:
    model.gradient_checkpointing_enable(); R["grad_ckpt"] = True
enc = [p for n, p in model.named_parameters() if "backbone" in n]; dec = [p for n, p in model.named_parameters() if "backbone" not in n]
opt = torch.optim.AdamW([{"params": enc, "lr": CFG["lr_enc"]}, {"params": dec, "lr": CFG["lr_dec"]}], weight_decay=1e-4)
steps_per_ep = len(Xtr) // (CFG["bs"] * CFG["accum"]); total = steps_per_ep * CFG["epochs"]; warm = min(300, total // 10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
scaler = torch.amp.GradScaler("cuda")
RENAMES = (("attention.attention.query.", "attention.q_proj."), ("attention.attention.key.", "attention.k_proj."),
           ("attention.attention.value.", "attention.v_proj."), ("attention.output.dense.", "attention.o_proj."))
def match_keys(sd, expected):  # copy of depthwizard.model._match_keys: transformers versions name DINOv2 attention differently
    out = {}
    for k, v in sd.items():
        for a, b in RENAMES:
            for o, n in ((a, b), (b, a)):
                if k not in expected and o in k and k.replace(o, n) in expected: k = k.replace(o, n)
        out[k] = v
    return out
if CFG["init_from"]:  # warm start from an earlier run's best checkpoint
    ck = glob.glob(f"/kaggle/input/**/{CFG['init_from']}/best.pt", recursive=True)[0]
    sd = torch.load(ck, map_location="cpu")["state_dict"]
    model.load_state_dict(match_keys({k: v.float() for k, v in sd.items()}, set(model.state_dict())))
    STEP[0] = int(0.3 * total) + 1  # curriculum weight t = 1: the start model is already metric
    R["init_from"] = ck; log("initialised from", ck)

va_sub = np.random.RandomState(1).choice(len(Xva), min(300, len(Xva)), replace=False)
SAMPLE_P = None
if CFG["strat_sampling"]:
    # height-class sampling (CHMv2 recipe): tile class from its 95th-percentile height; fixed share per class
    p95 = np.array([float(np.nanpercentile(y[::4, ::4].astype(np.float32), 95)) for y in Ytr])
    edges, share = [0, 2, 10, 25, 50, 1e4], np.array(CFG["strat_share"] or [0.10, 0.30, 0.30, 0.18, 0.12], dtype=float)
    cls = np.clip(np.searchsorted(edges, p95, side="right") - 1, 0, 4)
    present = np.array([(cls == c).any() for c in range(5)]); share = share * present; share /= share.sum()
    SAMPLE_P = np.array([share[c] / (cls == c).sum() for c in cls]); SAMPLE_P /= SAMPLE_P.sum()
    R["strat_sampling"] = dict(tiles_per_class=[int((cls == c).sum()) for c in range(5)], share=share.tolist())
if CFG["oversample_tall"] > 0:  # alone, or multiplied onto the height-class draw
    tall = np.array([float(np.mean(np.nan_to_num(y[::4, ::4].astype(np.float32)) > 20)) for y in Ytr])
    boost = 1 + CFG["oversample_tall"] * tall / max(tall.mean(), 1e-6)  # avg-tall tile: (1+k)x, none: 1x
    SAMPLE_P = boost if SAMPLE_P is None else SAMPLE_P * boost
    SAMPLE_P = SAMPLE_P / SAMPLE_P.sum()
    R["oversample"] = dict(frac_tiles_with_tall=float((tall > 0.01).mean()), max_over_min_prob=float(SAMPLE_P.max() / SAMPLE_P.min()))

EMA = None
if CFG["ema"] > 0:  # weight EMA: smoother, usually better-generalising weights at no training cost
    EMA = copy.deepcopy(model).eval()
    for p_ in EMA.parameters(): p_.requires_grad_(False)
def ema_update():
    with torch.no_grad():
        d = min(CFG["ema"], (1 + STEP[0]) / (10 + STEP[0]))  # warm-up: follow the raw weights early on
        for e, m in zip(EMA.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point: e.mul_(d).add_(m.detach(), alpha=1 - d)
            else: e.copy_(m)
hist, best = [], (1e9, -1)
if NGPU > 1: DP = torch.nn.DataParallel(_Depth(model))
R["mem"] = [dict(ep=-1, step=0, **mem())]; log("RAM", R["mem"][-1])
try:
    for ep in range(CFG["epochs"]):
        model.train(); L = []; t_ep = time.time()
        if SAMPLE_P is not None:  # stratified / tall-oversampled draw
            order = np.random.choice(len(Xtr), len(Xtr), replace=True, p=SAMPLE_P)
        else:
            order = np.random.permutation(len(Xtr))
        for k in range(0, len(order) - CFG["bs"] + 1, CFG["bs"]):
            if (k // CFG["bs"]) % 250 == 0 and k:
                m_ = mem(); R["mem"].append(dict(ep=ep, step=k // CFG["bs"], **m_))
                if (k // CFG["bs"]) % 1000 == 0: log("RAM", R["mem"][-1])
                if DP is not None and m_["avail_gb"] < MEM_FLOOR_GB:  # end this epoch early, continue on one GPU
                    log("RAM low, ending epoch early and switching to one GPU", m_)
                    R["gpu_fallback"] = dict(ep=ep, step=k // CFG["bs"], **m_)
                    DP = None; gc.collect(); torch.cuda.empty_cache()
                    CFG["bs"] //= NGPU; CFG["accum"] *= NGPU; R["gpus"].update(fallback_bs=CFG["bs"], fallback_accum=CFG["accum"])
                    break
            b = np.sort(order[k:k + CFG["bs"]])
            x = torch.from_numpy(Xtr[b]).to(dev, non_blocking=True); y = torch.from_numpy(Ytr[b].astype(np.float32)).to(dev)
            y = torch.where(torch.isfinite(y), y.clamp(min=0), y)  # the head is non-negative; ~3 % of LiDAR AGL (water) is < 0
            x, y = augment(x, y)
            with torch.autocast("cuda", dtype=torch.float16):
                p = forward(model, norm_in(x), y.shape[-2:])
            loss = loss_fn(p.float(), y) / CFG["accum"]
            scaler.scale(loss).backward(); L.append(loss.item() * CFG["accum"])
            if (k // CFG["bs"] + 1) % CFG["accum"] == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); STEP[0] += 1
                if EMA is not None: ema_update()
        M = EMA if EMA is not None else model  # the copy that is validated, selected and shipped
        Pv = predict(M, Xva[va_sub]); gv = Yva[va_sub].astype(np.float32)
        r = dict(ep=ep, train_loss=float(np.mean(L)), minutes=(time.time() - t_ep) / 60, **{f"val_{k}": v for k, v in pooled(Pv, gv).items()})
        TALL = []  # (sum |err|, count) on val pixels >= 20 m, per domain
        def tall_err(P_, G_):
            m_ = np.isfinite(G_) & (G_ >= 20); TALL.append((float(np.abs(P_[m_] - G_[m_]).sum()), int(m_.sum())))
        tall_err(Pv, gv)
        if EXTRA_VAL:  # select on all domains: mean of GAMUS-val and each extra val RMSE
            doms = [r["val_rmse"]]
            for name, (xv, yv) in EXTRA_VAL.items():
                pe = predict(M, xv); rn = pooled(pe, yv.astype(np.float32)); tall_err(pe, yv.astype(np.float32)); r.update({f"{name}val_{k}": v for k, v in rn.items()}); doms.append(rn["rmse"])
            r["val_rmse_gamus"] = r["val_rmse"]; r["val_rmse"] = float(np.mean(doms))
        r["val_tall_mae"] = float(np.mean([a / c for a, c in TALL if c > 0])) if any(c for _, c in TALL) else float("nan")
        gc.collect(); r["ram"] = mem(); R["mem"].append(dict(ep=ep, step=-1, **r["ram"]))
        hist.append(r); R["history"] = hist; log(r)
        score = r["val_tall_mae"] if CFG["select_on"] == "tall" else r["val_rmse"]
        if CFG["save_every_epoch"]:
            torch.save({"state_dict": {k: v.half() for k, v in M.state_dict().items()}, "meta": dict(variant=CFG["model"], epoch=ep)},
                       f"{OUT}/ep{ep}.pt")
        if score < best[0]:
            best = (score, ep); torch.save({"state_dict": {k: v.half() for k, v in M.state_dict().items()},
                        "meta": dict(variant=CFG["model"], in_size=IN, tile=512, gsd_m=0.66, run=CFG["name"], epoch=ep,
                                     val_rmse=r["val_rmse"], ema=CFG["ema"], output="metres above ground (nDSM)",
                                     normalisation=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                                     train_sets=["gamus"] + _extras)}, f"{OUT}/best.pt")
        R["best_epoch"] = best[1]; save()
        if (time.time() - T0) / 3600 > CFG["time_budget_h"] * 0.6: log("time budget: stopping training"); break
except Exception:
    R["train_error"] = traceback.format_exc(); save(); raise

del Xtr, Ytr; EMA = None; DP = None; gc.collect()  # free the EMA copy and the GPU split before the evaluation passes
sd = torch.load(f"{OUT}/best.pt")["state_dict"]; model.load_state_dict({k: v.float() for k, v in sd.items()}); model.eval()
log("loaded best epoch", best[1])

# full val with best model
Pv = predict(model, Xva); R["val_full"] = pooled(Pv, Yva.astype(np.float32)); save(); del Pv
for name, (Xe, Ye, ite) in EXTRA_TEST.items():  # held-out regions / cities (never used for training or selection)
    xt = np.asarray(Xe[ite]); Pn = predict(model, xt); Gn = np.asarray(Ye[ite]).astype(np.float32)
    R[f"{name}_test"] = dict(n_tiles=len(xt), pooled=pooled(Pn, Gn), zero=pooled(np.zeros_like(Gn), Gn),
                             by_height=breakdown(Pn, Gn, None, [name] * len(Gn))["by_height"])
    log(f"{name}_test", json.dumps(R[f"{name}_test"]["pooled"])); save(); del Pn

# ---------------- test (once) ----------------
te_ids, Xte, Yte, Cte = load("test", cities=[hc] if hc else None)
if CFG["smoke"]: te_ids, Xte, Yte, Cte = te_ids[:48], Xte[:48], Yte[:48], (Cte[:48] if Cte is not None else None)
Yte = Yte.astype(np.float32); log("test", Xte.shape)
Pt = predict(model, Xte)
R["test"] = dict(n_tiles=len(te_ids), pooled=pooled(Pt, Yte), per_tile_mean=per_tile(Pt, Yte), **breakdown(Pt, Yte, Cte, te_ids))
# baselines on identical tiles
az, am = Acc(), Acc()
for g in Yte:
    az.add(np.zeros_like(g), g); am.add(np.full_like(g, np.nanmean(g)), g)
R["test_baselines"] = dict(zero=az.result(), per_tile_mean_ORACLE_uses_gt=am.result())
log("test", json.dumps(R["test"]["pooled"])); save()
# sample predictions for visual checks and the viewer
sel = np.linspace(0, len(Xte) - 1, 16).astype(int)
np.savez_compressed(f"{OUT}/test_samples.npz", ids=np.array(te_ids)[sel], rgb=Xte[sel], gt=Yte[sel], pred=Pt[sel].astype(np.float32),
                    cls=Cte[sel] if Cte is not None else np.zeros(1))
del Pt

# TTA: accuracy gain and whether the spread predicts error (subset)
try:
    sub = np.random.RandomState(2).choice(len(Xte), min(CFG["n_tta_eval"], len(Xte)), replace=False)
    Pm, Ps = predict(model, Xte[sub], bs=max(1, 8 * 518 ** 2 // IN ** 2), tta=True); G = Yte[sub]; P1 = predict(model, Xte[sub])
    v = np.isfinite(G); v[:, 1::2] = False; v[:, :, 1::2] = False  # every 4th pixel is plenty for the calibration curve
    err = np.abs(Pm - G)[v]; sd_ = Ps[v]
    qs = np.quantile(sd_, np.linspace(0, 1, 11)); bins = np.clip(np.searchsorted(qs, sd_, side="right") - 1, 0, 9)
    from scipy.stats import spearmanr
    rho = spearmanr(sd_[::20], err[::20]).correlation
    R["tta"] = dict(n_tiles=len(sub), single=pooled(P1, G), tta_mean=pooled(Pm, G), spearman_std_vs_abs_err=float(rho),
                    err_by_std_decile=[dict(std_lo=float(qs[i]), std_hi=float(qs[i + 1]), mae=float(err[bins == i].mean()),
                                            rmse=float(np.sqrt((err[bins == i] ** 2).mean()))) for i in range(10)])
    k8 = sub[:4]; np.savez_compressed(f"{OUT}/tta_samples.npz", ids=np.array(te_ids)[k8], mean=Pm[:4], std=Ps[:4], gt=G[:4])
    log("tta", json.dumps({k: R["tta"][k] for k in ("single", "tta_mean", "spearman_std_vs_abs_err")})); save()
    del Pm, Ps, P1
except Exception:
    R["tta_error"] = traceback.format_exc(); save()

# zero-shot baseline: pretrained DA-V2 (relative depth) + one global affine fitted on train tiles
if CFG["zeroshot_baseline"]:
    try:
        zs = AutoModelForDepthEstimation.from_pretrained(f"depth-anything/Depth-Anything-V2-{CFG['model']}-hf").to(dev)
        _, Xf, Yf, _, keep = load("train", exclude=hc, ram=False); fit = np.random.RandomState(3).choice(keep, 16 if CFG["smoke"] else 200, replace=False)
        Pf = predict(zs, np.asarray(Xf[np.sort(fit)])); Gf = np.asarray(Yf[np.sort(fit)], np.float32); v = np.isfinite(Gf)
        a = np.polyfit(Pf[v][::20], Gf[v][::20], 1)
        sub = np.random.RandomState(4).choice(len(Xte), min(800, len(Xte)), replace=False)
        Pz = predict(zs, Xte[sub]); R["test_baselines"]["zeroshot_global_affine"] = dict(n_tiles=len(sub), **pooled(a[0] * Pz + a[1], Yte[sub]))
        log("zeroshot", R["test_baselines"]["zeroshot_global_affine"]); save()
    except Exception:
        R["zeroshot_error"] = traceback.format_exc(); save()

# visual montage: RGB | GT | pred | error for 8 samples
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s = np.load(f"{OUT}/test_samples.npz")
fig, ax = plt.subplots(8, 4, figsize=(16, 32))
for r in range(8):
    k = r * 2; vmax = max(10, np.nanpercentile(s["gt"][k], 99))
    ax[r, 0].imshow(s["rgb"][k]); ax[r, 0].set_title(str(s["ids"][k]))
    ax[r, 1].imshow(s["gt"][k], vmin=0, vmax=vmax); ax[r, 1].set_title("LiDAR nDSM")
    ax[r, 2].imshow(s["pred"][k], vmin=0, vmax=vmax); ax[r, 2].set_title("predicted")
    im = ax[r, 3].imshow(s["pred"][k] - s["gt"][k], cmap="RdBu_r", vmin=-10, vmax=10); ax[r, 3].set_title("pred - gt (m)")
    for a_ in ax[r]: a_.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/montage_pred.png", dpi=55)
R["runtime_min"] = (time.time() - T0) / 60; save(); log("DONE")
