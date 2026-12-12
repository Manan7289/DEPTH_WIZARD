"""Above-ground height (nDSM) inference with a fine-tuned Depth Anything V2.

The network was trained on 512x512 tiles at MODEL_GSD metres per pixel (fed to the network at 518x518).
Inference reproduces that: the caller resamples the image to MODEL_GSD, and we run overlapping 512 px tiles
blended with a smooth (Hann) window. Test-time augmentation (flips / 90-degree rotations) gives a better mean
and a per-pixel spread that is used as the uncertainty map (measured Spearman 0.78 against the real error).

Two backends:
  * PyTorch (default): ``.pt`` checkpoints; several comma-separated checkpoints form an ensemble.
  * ONNX Runtime: ``.onnx`` files produced by ``depthwizard export-onnx`` (no PyTorch needed at inference).
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_GSD = 0.66          # metres per pixel the model was trained at (GAMUS 0.33 m tiles downsampled 2x)
TILE, IN = 512, 518
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
CONFIGS = Path(__file__).parent / "configs"


# DINOv2 attention weights were renamed in newer transformers releases (Kaggle's image writes the new names; older
# installs expect the old ones). Checkpoints from either side load on either side.
_ATTN_RENAMES = (("attention.attention.query.", "attention.q_proj."), ("attention.attention.key.", "attention.k_proj."),
                 ("attention.attention.value.", "attention.v_proj."), ("attention.output.dense.", "attention.o_proj."))


def _match_keys(sd: dict, expected: set) -> dict:
    """Rename state-dict keys between the two transformers naming schemes, towards the names ``expected`` uses."""
    out = {}
    for k, v in sd.items():
        if k not in expected:
            for a, b in _ATTN_RENAMES:
                hit = next((k.replace(o, n) for o, n in ((a, b), (b, a)) if o in k and k.replace(o, n) in expected), None)
                if hit:
                    k = hit
                    break
        out[k] = v
    return out


def _load_torch_net(path: Path, device: str, default_variant: str = "Small"):
    import torch
    from transformers import AutoConfig, AutoModelForDepthEstimation

    ck = torch.load(path, map_location="cpu", weights_only=True)
    # newer checkpoints carry metadata (backbone size, input size); older ones are a bare state_dict
    meta = dict(ck["meta"]) if isinstance(ck, dict) and "meta" in ck else {}
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    if "variant" not in meta:  # older checkpoints: infer the backbone from its embedding width
        width = sd["backbone.embeddings.cls_token"].shape[-1]
        meta["variant"] = {384: "Small", 768: "Base", 1024: "Large"}.get(width, default_variant)
    # architecture config ships with the package, so no network access is needed at inference time
    cfg = AutoConfig.from_pretrained(CONFIGS / meta["variant"])
    net = AutoModelForDepthEstimation.from_config(cfg)
    net.load_state_dict(_match_keys({k: v.float() for k, v in sd.items()}, set(net.state_dict())))
    return net.to(device).eval(), meta


class HeightModel:
    """Tiled, test-time-augmented nDSM prediction. ``predict(rgb)`` -> (ndsm, spread), both in metres."""

    def __init__(self, weights: str | None = None, device: str | None = None, threads: int | None = None,
                 progress=None):
        from .weights import resolve

        paths = resolve(weights, progress)
        threads = threads or int(os.environ.get("DEPTHWIZARD_THREADS", "4"))
        self.nets, self.in_sizes, self.meta, self.backend = [], [], {}, None
        self.files = [p.name for p in paths]
        for path in paths:
            if path.suffix == ".onnx":
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = threads
                providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
                sess = ort.InferenceSession(str(path), so, providers=providers)
                meta = json.loads(sess.get_modelmeta().custom_metadata_map.get("depthwizard", "{}"))
                self.nets.append(sess); self.in_sizes.append(int(meta.get("in_size", IN)))
                self.backend = self.backend or "onnx"
                self.device = "onnx:" + providers[0]
            else:
                import torch

                torch.set_num_threads(threads)
                self.device = device or os.environ.get("DEPTHWIZARD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
                net, meta = _load_torch_net(path, self.device)
                self.nets.append(net); self.in_sizes.append(int(meta.get("in_size", IN)))
                self.backend = self.backend or "torch"
            self.meta = self.meta or meta
        self.in_size = self.in_sizes[0]
        log.info("height model ready: %s (%s, %s)", ",".join(self.files), self.backend, self.device)

    def info(self) -> dict:
        meta = getattr(self, "meta", {})
        return dict(files=getattr(self, "files", []), backend=getattr(self, "backend", None),
                    device=getattr(self, "device", None), variant=meta.get("variant"), run=meta.get("run"))

    # ------------------------------------------------------------------ network
    def _forward(self, batch, net=0):
        """batch: float32 (B,3,512,512) in [0,1] -> (B,512,512) heights from ensemble member ``net``."""
        size = self.in_sizes[net]
        if self.backend == "onnx":
            from PIL import Image

            def rs(a, shape):
                return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize(shape, Image.BILINEAR))

            x = np.stack([np.stack([rs(c, (size, size)) for c in b]) for b in batch])
            x = ((x - MEAN) / STD).astype(np.float32)
            sess = self.nets[net]
            p = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            return np.stack([rs(o, batch.shape[-2:][::-1]) for o in p])
        import torch
        import torch.nn.functional as F

        x = torch.from_numpy(batch).to(self.device)
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - torch.from_numpy(MEAN).to(self.device)) / torch.from_numpy(STD).to(self.device)
        with torch.no_grad():
            p = self.nets[net](pixel_values=x).predicted_depth[:, None]
            p = F.interpolate(p, size=batch.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return p.float().cpu().numpy()

    def _predict_tile(self, t, n_tta):
        """Optionally average over input scales too (DEPTHWIZARD_SCALES="0.7,1,1.4"): structures whose size
        differs from the training scale are then seen at a familiar size by at least one pass. Off by default: on 16
        GAMUS test tiles scales 0.8,1,1.25 scored RMSE 5.47 m vs 5.44 m single-scale (v3a-base), at 3x the time."""
        scales = [float(x) for x in os.environ.get("DEPTHWIZARD_SCALES", "1").split(",") if x]
        if len(scales) > 1:
            from PIL import Image

            def resize(a, n):  # HxW float -> n x n
                return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((n, n), Image.BILINEAR))

            means, spreads = [], []
            for sc in scales:
                c = int(round(TILE / sc))
                if c < 64:
                    continue
                t2 = t if c == TILE else np.stack([resize(ch, c) for ch in t])
                m, sd = self._predict_tile_at(t2, n_tta)
                means.append(m if c == TILE else resize(m, TILE))
                spreads.append(sd if c == TILE else resize(sd, TILE))
            ms, ss = np.stack(means), np.stack(spreads)
            return ms.mean(0), np.sqrt((ss ** 2).mean(0) + ms.var(0))  # scale disagreement adds to uncertainty
        return self._predict_tile_at(t, n_tta)

    def _predict_tile_at(self, t, n_tta):
        """t: (3,512,512) float. Returns mean and std over n_tta dihedral variants (std=0 if n_tta==1)."""
        variants = [(k, f) for f in (False, True) for k in range(4)][:max(1, n_tta)]
        xs = []
        for k, f in variants:
            v = np.rot90(t, k, axes=(1, 2))
            v = v[:, :, ::-1] if f else v
            xs.append(np.ascontiguousarray(v))
        back = []
        members = range(len(self.nets)) if hasattr(self, "nets") else [None]
        for net in members:  # every ensemble member sees every variant
            outs = np.concatenate([self._forward(x[None]) if net is None else self._forward(x[None], net) for x in xs])
            back += self._unrotate(outs, variants)
        back = np.stack(back)
        return back.mean(0), (back.std(0) if len(back) > 1 else np.zeros_like(back[0]))

    @staticmethod
    def _unrotate(outs, variants):
        back = []
        for o, (k, f) in zip(outs, variants):
            o = o[:, ::-1] if f else o
            back.append(np.rot90(o, -k))
        return back

    # ------------------------------------------------------------------ public
    def predict(self, rgb, n_tta=4, overlap=128, progress=None):
        """rgb: (H,W,3) uint8 already at MODEL_GSD. Returns (ndsm, spread) float32 (H,W) in metres."""
        H, W = rgb.shape[:2]
        ph, pw = max(0, TILE - H), max(0, TILE - W)
        img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else rgb
        Hp, Wp = img.shape[:2]
        step = TILE - overlap
        ys = list(range(0, max(1, Hp - TILE) + 1, step))
        xs = list(range(0, max(1, Wp - TILE) + 1, step))
        if ys[-1] != Hp - TILE:
            ys.append(Hp - TILE)
        if xs[-1] != Wp - TILE:
            xs.append(Wp - TILE)
        w1 = np.hanning(TILE + 2)[1:-1].astype(np.float32)
        win = np.outer(w1, w1) + 1e-3
        acc = np.zeros((Hp, Wp), np.float32); acc2 = np.zeros_like(acc); wsum = np.zeros_like(acc)
        n, total = 0, len(ys) * len(xs)
        for y in ys:
            for x in xs:
                t = img[y:y + TILE, x:x + TILE].transpose(2, 0, 1).astype(np.float32) / 255.
                m, s = self._predict_tile(t, n_tta)
                acc[y:y + TILE, x:x + TILE] += m * win
                acc2[y:y + TILE, x:x + TILE] += s * win
                wsum[y:y + TILE, x:x + TILE] += win
                n += 1
                if progress:
                    progress(n, total)
        nd = (acc / wsum)[:H, :W]; sp = (acc2 / wsum)[:H, :W]
        return np.clip(nd, 0, None).astype(np.float32), sp.astype(np.float32)


def export_onnx(weights: str, out_path: str | os.PathLike, opset: int = 17) -> Path:
    """Export one checkpoint to ONNX (input: normalised (B,3,518,518) float32; output: (B,518,518) metres)."""
    import torch

    from .weights import resolve_one

    path = resolve_one(weights)
    net, meta = _load_torch_net(path, "cpu")
    size = int(meta.get("in_size", IN))

    class Wrapped(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).predicted_depth

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Wrapped(net).eval(), torch.zeros(1, 3, size, size), str(out), opset_version=opset,
                      input_names=["pixel_values"], output_names=["height_m"],
                      dynamic_axes={"pixel_values": {0: "batch"}, "height_m": {0: "batch"}}, dynamo=False)
    try:  # record preprocessing next to the graph so the runtime needs no side files
        import onnx

        m = onnx.load(str(out))
        entry = m.metadata_props.add()
        entry.key, entry.value = "depthwizard", json.dumps(dict(meta, in_size=size, gsd_m=MODEL_GSD, source=path.name))
        onnx.save(m, str(out))
    except ImportError:
        log.warning("package 'onnx' not installed: exported graph carries no metadata (defaults are used)")
    return out
