"""
run_etdrs_grid_fix.py
=====================
Controlled evaluation of two principled fixes to the ETDRS 9-sector grid
(eliminating 74-80% dead black mask padding, 3.05x outer blur, off-center FOV
clipping, and missing Optic-Disc canonicalization), compared strictly apples-to-apples
against the locked Fixed 3x3 Tile control (NB 04 & NB 05) and Old Masked ETDRS (NB 02).

Zero existing files in Finalized Approach/ or 04_Novel_Contribution_RegionPanel/ are modified.
All outputs are written exclusively to Finalized Approach/outputs/etdrs_grid_fix/.

Fixes tested (both OD-canonicalized: left eyes flipped so Optic Disc = Nasal = Right,
and 100% FOV coverage with zero missed outer retina):
  - Fix A (polar_etdrs): Central unmasked fovea square + 8 polar-rectified ETDRS wedges
    bounded dynamically by the actual retinal mask inside the FOV (~98-100% real pixels).
  - Fix B (unmasked_etdrs): 9 clean unmasked Cartesian square crops anchored at the 9
    anatomical ETDRS sector centroids (~90-100% real pixels, zero warping, zero masks).

Heads tested (5 seeds = (7, 13, 21, 42, 99), 40 epochs, val-only checkpoint selection):
  - GlobalLocalMaxPoolMIL (exact NB 02/04 head) on Fix A and Fix B
  - PositionAwareGlobalLocalMIL (+ learned 9-slot embedding) on Fix A, Fix B, AND Fixed 3x3 Tiles

Benchmarks (exact NB 04 & NB 05 metrics):
  1. APTOS held-out test (N = 733): Accuracy, AUROC, Kappa, Sens, Spec
  2. Messidor-2 external zero-shot (N = 1,744): Any DR & Referable DR AUROC + 5,000-draw
     paired bootstrap 95% CI vs Fixed 3x3 Tiles
  3. IDRiD pixel-level lesion localization (N = 81): Top-1 hit, Top-3 hit, chance,
     hit lift above chance, and 5,000-draw paired bootstrap 95% CI vs Fixed 3x3 Tiles
  4. Messidor-2 in-domain 5-fold Stratified CV (Referable DR & Any DR)
"""

import os
import sys
import json
import time
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.models import DenseNet121_Weights, densenet121

ROOT = Path("/home/faraz/Projects/adip")
FINAL_DIR = ROOT / "Finalized Approach"
OUT_DIR = FINAL_DIR / "outputs" / "etdrs_grid_fix"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "04_Novel_Contribution_RegionPanel/code"))
from run_optionA_highres import (
    MEAN,
    STD,
    GlobalLocalMaxPoolMIL,
    ben_graham_normalize,
    fov_tight_square,
    img_to_norm_tensor,
    train_5seeds,
)
from train_fovea_locator import FoveaDiscLocator

APTOS_IMG_DIR = ROOT / "dataset/Aptos-original/archive/aptos2019-blindness-detection/train_images"
MESSIDOR_IMG_DIR = ROOT / "dataset/Messidor2/images"
IDRID_SEG_DIR = ROOT / "dataset/IDRiD/A. Segmentation"

LOCATOR_PATH = FINAL_DIR / "outputs/fovea_disc_locator.pt"
REGION_DIR = FINAL_DIR / "outputs/region_panel"
TILE_DIR = FINAL_DIR / "outputs/fixed_tile_control"
LOC_COMP_DIR = FINAL_DIR / "outputs/lesion_localization_comparison"

SEEDS = (7, 13, 21, 42, 99)
EPOCHS = 40
QUAD_ANGLES = ((-135.0, -45.0), (-45.0, 45.0), (45.0, 135.0), (135.0, 225.0))  # Sup, Nasal(OD), Inf, Temp
SECTOR_CAN_NAMES = (
    "Central",
    "In-Sup", "In-Nasal", "In-Inf", "In-Temp",
    "Out-Sup", "Out-Nasal", "Out-Inf", "Out-Temp",
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Clean OD-Canonicalized Crop Extractors (Fix A: Polar, Fix B: Unmasked)
# ---------------------------------------------------------------------------
def _ray_extent_to_real_retina(gray256, s, fx, fy, thetas, r_min, r_fov_margin=0.96):
    """For each angle in `thetas`, find the furthest real retinal pixel inside the FOV circle (fast 256x256 mask)."""
    c = s / 2.0
    r_fov = c * r_fov_margin
    dx, dy = fx - c, fy - c
    ct, st = np.cos(thetas), np.sin(thetas)
    b = 2.0 * (dx * ct + dy * st)
    cc = dx * dx + dy * dy - r_fov * r_fov
    r_circle = (-b + np.sqrt(np.maximum(0.0, b * b - 4.0 * cc))) / 2.0

    sc = 256.0 / float(s)
    n_steps = 64
    fracs = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)[:, None]  # (S, 1)
    r_grid = r_min + fracs * np.maximum(1.0, r_circle[None, :] - r_min)  # (S, A)
    xs = np.clip(np.round((fx + r_grid * ct[None, :]) * sc).astype(np.int32), 0, 255)
    ys = np.clip(np.round((fy + r_grid * st[None, :]) * sc).astype(np.int32), 0, 255)
    valid = gray256[ys, xs] > 12  # (S, A)
    idx = np.arange(n_steps, dtype=np.int32)[:, None]
    last_valid = np.where(valid, idx, -1).max(axis=0)
    r_real = np.where(
        last_valid >= 3,
        r_min + (last_valid / float(n_steps - 1)) * np.maximum(1.0, r_circle - r_min),
        r_circle,
    )
    r_out = np.minimum(r_circle, r_real * 0.98)
    r_out = np.maximum(r_out, r_min + max(12.0, s * 0.04))
    if len(r_out) >= 15:
        k = np.ones(15, dtype=np.float32) / 15.0
        r_out = np.convolve(np.pad(r_out, 7, mode="edge"), k, mode="valid")
    return r_out.astype(np.float32)


def canonicalize_eye(sq_bgr, fx, fy, odx, ody):
    """Flip horizontally if Optic Disc is left of Fovea so Nasal (OD) is ALWAYS on the Right."""
    s = sq_bgr.shape[0]
    flipped = False
    if odx < fx:
        sq_bgr = cv2.flip(sq_bgr, 1)
        fx = float(s) - fx
        odx = float(s) - odx
        flipped = True
    return sq_bgr, fx, fy, odx, ody, flipped


def extract_fixA_polar_crops(sq_rgb, sq_bg, fx, fy, gray256=None, out_size=224):
    """Fix A: Unmasked foveal square + 8 polar-rectified full-FOV ETDRS sectors (RGB & BG)."""
    s = sq_rgb.shape[0]
    if gray256 is None:
        gray256 = cv2.cvtColor(cv2.resize(sq_rgb, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    c = s / 2.0
    r1, r2 = c * 0.22, c * 0.55

    side_c = max(32, int(round(2.0 * r1)))
    x0 = max(0, min(s - side_c, int(round(fx - side_c / 2.0))))
    y0 = max(0, min(s - side_c, int(round(fy - side_c / 2.0))))

    maps = []
    for ring_idx in (0, 1):
        for a0, a1 in QUAD_ANGLES:
            thetas = np.deg2rad(np.linspace(a0, a1, out_size, dtype=np.float32))
            if ring_idx == 0:
                r_in = np.full(out_size, r1, dtype=np.float32)
                r_out = np.full(out_size, r2, dtype=np.float32)
            else:
                r_in = np.full(out_size, r2, dtype=np.float32)
                r_out = _ray_extent_to_real_retina(gray256, s, fx, fy, thetas, r2)
            frac = np.linspace(0.0, 1.0, out_size, dtype=np.float32)[:, None]
            rr = r_in[None, :] + frac * (r_out[None, :] - r_in[None, :])
            mx = (fx + rr * np.cos(thetas)[None, :]).astype(np.float32)
            my = (fy + rr * np.sin(thetas)[None, :]).astype(np.float32)
            maps.append((mx, my))

    out_views = []
    for view in (sq_rgb, sq_bg):
        crops = [cv2.resize(view[y0:y0 + side_c, x0:x0 + side_c], (out_size, out_size), interpolation=cv2.INTER_AREA)]
        for mx, my in maps:
            crops.append(cv2.remap(view, mx, my, interpolation=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)))
        out_views.append(crops)
    return out_views[0], out_views[1]


def compute_fixB_boxes(sq_rgb, fx, fy, gray256=None):
    """Compute exact (x0, y0, side) square crop boxes for Fix B Unmasked Anatomical ETDRS."""
    s = sq_rgb.shape[0]
    if gray256 is None:
        gray256 = cv2.cvtColor(cv2.resize(sq_rgb, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    c = s / 2.0
    r1, r2 = c * 0.22, c * 0.55
    side_c = int(round(s * (280.0 / 1024.0)))
    side_in = int(round(s * (340.0 / 1024.0)))
    side_out = int(round(s * (380.0 / 1024.0)))

    def box_at(cx, cy, side):
        side = max(32, min(s, side))
        bx0 = max(0, min(s - side, int(round(cx - side / 2.0))))
        by0 = max(0, min(s - side, int(round(cy - side / 2.0))))
        return (bx0, by0, side)

    boxes = [box_at(fx, fy, side_c)]
    for ring_idx in (0, 1):
        for a0, a1 in QUAD_ANGLES:
            th_arr = np.deg2rad(np.linspace(a0 + 10.0, a1 - 10.0, 16, dtype=np.float32))
            th_mid = np.deg2rad(0.5 * (a0 + a1))
            if ring_idx == 0:
                rm = 0.5 * (r1 + r2)
                boxes.append(box_at(fx + rm * math.cos(th_mid), fy + rm * math.sin(th_mid), side_in))
            else:
                r_ext = float(np.median(_ray_extent_to_real_retina(gray256, s, fx, fy, th_arr, r2)))
                rm = 0.5 * (r2 + r_ext)
                boxes.append(box_at(fx + rm * math.cos(th_mid), fy + rm * math.sin(th_mid), side_out))
    return boxes


def extract_fixB_unmasked_crops(sq_rgb, sq_bg, fx, fy, gray256=None, out_size=224):
    """Fix B: 9 clean unmasked Cartesian squares anchored on the 9 ETDRS sector centroids."""
    boxes = compute_fixB_boxes(sq_rgb, fx, fy, gray256=gray256)
    out_views = []
    for view in (sq_rgb, sq_bg):
        crops = [
            cv2.resize(view[by0:by0 + bs, bx0:bx0 + bs], (out_size, out_size), interpolation=cv2.INTER_AREA)
            for (bx0, by0, bs) in boxes
        ]
        out_views.append(crops)
    return out_views[0], out_views[1], boxes


# ---------------------------------------------------------------------------
# 2. Fast Feature Extraction (Both Fix A & Fix B in a Single Disk Pass!)
# ---------------------------------------------------------------------------
class SquareImageDataset(Dataset):
    def __init__(self, paths, side):
        self.paths = paths
        self.side = side

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.paths[idx]), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read {self.paths[idx]}")
        sq = fov_tight_square(img, target_side=self.side)
        rgb256 = cv2.cvtColor(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        loc_t = torch.from_numpy((rgb256 - MEAN) / STD).permute(2, 0, 1)
        return sq, loc_t, idx


@torch.no_grad()
def extract_both_fixes(paths, side, locator, backbone, device, cache_path, tag):
    if cache_path.exists():
        print(f"[{tag}] Loading cached features from {cache_path.name}", flush=True)
        return torch.load(cache_path, weights_only=False, map_location="cpu")

    t0 = time.time()
    N = len(paths)
    polar_feats = torch.zeros((N, 2, 9, 1024), dtype=torch.float16)
    unmasked_feats = torch.zeros((N, 2, 9, 1024), dtype=torch.float16)
    fovea_xy = np.zeros((N, 2), dtype=np.float32)
    od_xy = np.zeros((N, 2), dtype=np.float32)
    flipped_arr = np.zeros(N, dtype=bool)

    ds = SquareImageDataset(paths, side=side)
    dl = DataLoader(ds, batch_size=12, shuffle=False, num_workers=4, collate_fn=lambda b: b)

    def _build_one(item):
        (sq, _, idx), pred = item
        fx, fy, odx, ody = float(pred[0] * side), float(pred[1] * side), float(pred[2] * side), float(pred[3] * side)
        sq_can, fx_c, fy_c, odx_c, ody_c, fl = canonicalize_eye(sq, fx, fy, odx, ody)
        gray256 = cv2.cvtColor(cv2.resize(sq_can, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        bg_can = ben_graham_normalize(sq_can)
        p_rgb, p_bg = extract_fixA_polar_crops(sq_can, bg_can, fx_c, fy_c, gray256=gray256, out_size=224)
        u_rgb, u_bg, _ = extract_fixB_unmasked_crops(sq_can, bg_can, fx_c, fy_c, gray256=gray256, out_size=224)
        tensors = [img_to_norm_tensor(c_img) for grp in (p_rgb, p_bg, u_rgb, u_bg) for c_img in grp]
        return idx, (fx_c, fy_c), (odx_c, ody_c), fl, torch.stack(tensors)

    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for batch in dl:
            loc_in = torch.stack([b[1] for b in batch]).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = locator(loc_in).cpu().numpy()

            results = list(pool.map(_build_one, zip(batch, preds)))
            meta = []
            chunks_list = []
            for idx, f_xy, o_xy, fl, t36 in results:
                fovea_xy[idx] = f_xy
                od_xy[idx] = o_xy
                flipped_arr[idx] = fl
                meta.append(idx)
                chunks_list.append(t36)

            all_t = torch.cat(chunks_list, dim=0)  # (B*36, 3, 224, 224)
            outs = []
            for s0 in range(0, len(all_t), 72):
                chunk = all_t[s0:s0 + 72].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    fmap = backbone.features(chunk)
                    vec = F.adaptive_avg_pool2d(F.relu(fmap, inplace=True), (1, 1)).flatten(1)
                outs.append(vec.half().cpu())
            vecs = torch.cat(outs, dim=0).view(len(meta), 4, 9, 1024)
            for bi, idx in enumerate(meta):
                polar_feats[idx, 0] = vecs[bi, 0]
                polar_feats[idx, 1] = vecs[bi, 1]
                unmasked_feats[idx, 0] = vecs[bi, 2]
                unmasked_feats[idx, 1] = vecs[bi, 3]

            done += len(meta)
            if done % 240 == 0 or done == N:
                print(f"  [{tag}] {done}/{N} ({done / max(time.time() - t0, 1e-6):.1f} img/s)", flush=True)

    payload = {
        "polar": polar_feats,
        "unmasked": unmasked_feats,
        "fovea_can": fovea_xy,
        "od_can": od_xy,
        "flipped": flipped_arr,
    }
    torch.save(payload, cache_path)
    print(f"[{tag}] Cached in {time.time() - t0:.1f}s -> {cache_path.name}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# 3. Position-Aware Global-Local MIL Head (Same Capacity + 9-Slot Embedding)
# ---------------------------------------------------------------------------
class PositionAwareGlobalLocalMIL(nn.Module):
    """Exact same GlobalLocalMaxPoolMIL + a learned per-slot bias/embedding (9 x 256)."""

    def __init__(self, sec_dim, glob_dim, hidden=256, drop=0.30):
        super().__init__()
        self.sec_norm = nn.LayerNorm(sec_dim)
        self.sec_fc1 = nn.Linear(sec_dim, hidden)
        self.pos_emb = nn.Parameter(torch.zeros(1, 9, hidden))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.sec_drop = nn.Dropout(drop)
        self.sec_fc2 = nn.Linear(hidden, 1)

        self.glob_mlp = nn.Sequential(
            nn.LayerNorm(glob_dim),
            nn.Dropout(drop),
            nn.Linear(glob_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_sec, x_glob):
        h = self.sec_fc1(self.sec_drop(self.sec_norm(x_sec))) + self.pos_emb
        h = F.gelu(h)
        s_logits = self.sec_fc2(self.sec_drop(h)).squeeze(-1)  # (B, 9)
        loc_logit = s_logits.max(dim=1).values
        glob_logit = self.glob_mlp(x_glob).squeeze(-1)
        w = torch.sigmoid(self.alpha)
        logit = (1.0 - w) * glob_logit + w * loc_logit
        return logit, s_logits


def train_5seeds_generic(model_cls, name, tr_s, tr_g, tr_y, va_s, va_g, va_y, te_s, te_g, te_y, device, seeds=SEEDS, epochs=EPOCHS):
    """Matches run_optionA_highres.train_5seeds protocol strictly (val-only checkpoint selection)."""
    tr_s, tr_g, tr_y = tr_s.to(device), tr_g.to(device), tr_y.float().to(device)
    va_s, va_g, va_y = va_s.to(device), va_g.to(device), va_y.float().to(device)
    te_s, te_g = te_s.to(device), te_g.to(device)
    te_y_np = te_y.numpy()

    sec_dim, glob_dim = tr_s.shape[-1], tr_g.shape[-1]
    states = []
    all_probs = []
    accs = []
    n_tr = len(tr_y)

    for seed in seeds:
        set_seed(seed)
        model = model_cls(sec_dim, glob_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_score = -1.0
        best_state = None
        bs = 64
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                logit, _ = model(tr_s[idx], tr_g[idx])
                loss = F.binary_cross_entropy_with_logits(logit, tr_y[idx])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vl, _ = model(va_s, va_g)
                vp = torch.sigmoid(vl).cpu().numpy()
                vy = va_y.cpu().numpy()
                vacc = ((vp >= 0.5) == vy).mean()
                vauc = metrics.roc_auc_score(vy, vp)
                score = vacc + 0.1 * vauc
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            tl, _ = model(te_s, te_g)
            tp = torch.sigmoid(tl).cpu().numpy()
        acc = ((tp >= 0.5) == te_y_np).mean() * 100.0
        accs.append(acc)
        all_probs.append(tp)
        states.append(best_state)

    ens_probs = np.mean(all_probs, axis=0)
    ens_acc = ((ens_probs >= 0.5) == te_y_np).mean() * 100.0
    ens_auc = metrics.roc_auc_score(te_y_np, ens_probs)
    print(f"  [{name:26s}] APTOS: mean={np.mean(accs):.2f}%+/-{np.std(accs):.2f}% | ens={ens_acc:.2f}% | AUROC={ens_auc:.4f}", flush=True)
    return ens_probs, np.array(accs), states


@torch.no_grad()
def predict_ensemble(model_cls, states, x_sec, x_glob, device):
    x_sec, x_glob = x_sec.to(device), x_glob.to(device)
    sec_dim, glob_dim = x_sec.shape[-1], x_glob.shape[-1]
    probs_list = []
    sec_probs_list = []
    for st in states:
        m = model_cls(sec_dim, glob_dim).to(device)
        m.load_state_dict(st)
        m.eval()
        lg, slg = m(x_sec, x_glob)
        probs_list.append(torch.sigmoid(lg).cpu().numpy())
        sec_probs_list.append(torch.sigmoid(slg).cpu().numpy())
    return np.mean(probs_list, axis=0), np.mean(sec_probs_list, axis=0)


def paired_auc_bootstrap(y_true, scores_a, scores_b, draws=5000, seed=42):
    """5,000-draw stratified paired bootstrap for AUROC(a) - AUROC(b)."""
    rng = np.random.default_rng(seed)
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    diffs = np.empty(draws, dtype=np.float64)
    for d in range(draws):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        diffs[d] = metrics.roc_auc_score(y_true[idx], scores_a[idx]) - metrics.roc_auc_score(y_true[idx], scores_b[idx])
    obs = metrics.roc_auc_score(y_true, scores_a) - metrics.roc_auc_score(y_true, scores_b)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return obs, lo, hi


# ---------------------------------------------------------------------------
# 4. IDRiD Pixel-Level Lesion Localization (Exact NB 05 Formula!)
# ---------------------------------------------------------------------------
def fov_tight_square_with_mapper(img_bgr, target_side=1024):
    h, w = img_bgr.shape[:2]
    sc = min(1.0, 384.0 / float(max(h, w)))
    small = cv2.resize(img_bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 15)
    inv = 1.0 / sc
    x0, x1 = xs.min() * inv, (xs.max() + 1) * inv
    y0, y1 = ys.min() * inv, (ys.max() + 1) * inv
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = max(x1 - x0, y1 - y0) / 2.0
    side = max(2, int(round(2.0 * half)))
    ox0, oy0 = int(round(cx - half)), int(round(cy - half))

    def crop_arr(arr, interp=cv2.INTER_AREA):
        canvas = np.zeros((side, side, 3), dtype=arr.dtype) if arr.ndim == 3 else np.zeros((side, side), dtype=arr.dtype)
        sx0, sy0 = max(0, ox0), max(0, oy0)
        sx1, sy1 = min(w, ox0 + side), min(h, oy0 + side)
        canvas[sy0 - oy0:sy0 - oy0 + (sy1 - sy0), sx0 - ox0:sx0 - ox0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
        return cv2.resize(canvas, (target_side, target_side), interpolation=interp)

    return crop_arr(img_bgr, cv2.INTER_AREA), crop_arr


def build_polar_region_masks(side, fx, fy):
    """9 exact non-overlapping OD-canonicalized full-FOV ETDRS masks (Central + 4 Inner + 4 Outer)."""
    yy, xx = np.mgrid[0:side, 0:side]
    c = side / 2.0
    fov = (((xx - c) ** 2 + (yy - c) ** 2) <= ((c * 0.96) ** 2))
    r1, r2 = c * 0.22, c * 0.55
    dist = np.sqrt((xx - fx) ** 2 + (yy - fy) ** 2)
    ang = np.rad2deg(np.arctan2(yy - fy, xx - fx))  # [-180, 180]

    masks = np.zeros((9, side, side), dtype=bool)
    masks[0] = fov & (dist <= r1)
    # Quadrants: Sup (-135..-45), Nasal (-45..45), Inf (45..135), Temp (>=135 or <-135)
    q_masks = [
        (ang >= -135.0) & (ang < -45.0),
        (ang >= -45.0) & (ang < 45.0),
        (ang >= 45.0) & (ang < 135.0),
        (ang >= 135.0) | (ang < -135.0),
    ]
    for qi, qm in enumerate(q_masks):
        masks[1 + qi] = fov & (dist > r1) & (dist <= r2) & qm
        masks[5 + qi] = fov & (dist > r2) & qm
    return masks, fov


def build_unmasked_region_masks(side, boxes):
    yy, xx = np.mgrid[0:side, 0:side]
    c = side / 2.0
    fov = (((xx - c) ** 2 + (yy - c) ** 2) <= ((c * 0.96) ** 2))
    masks = np.zeros((9, side, side), dtype=bool)
    for k, (bx0, by0, bs) in enumerate(boxes):
        masks[k, by0:by0 + bs, bx0:bx0 + bs] = True
        masks[k] &= fov
    return masks, fov


def load_idrid_mask(path):
    if not path.exists():
        return None
    im = np.array(Image.open(path))
    return (im > 0) if im.ndim == 2 else (im.max(axis=-1) > 0)


@torch.no_grad()
def evaluate_idrid_localization(models_dict, locator, backbone, device):
    """Evaluate all new models on the exact same 81 IDRiD A. Segmentation scans as NB 05."""
    lesion_dirs = {
        "MA": ("1. Microaneurysms", "MA"),
        "HE": ("2. Haemorrhages", "HE"),
        "EX": ("3. Hard Exudates", "EX"),
        "SE": ("4. Soft Exudates", "SE"),
    }
    lesion_labels = {
        "ANY": "Any lesion",
        "MA": "Microaneurysms",
        "HE": "Haemorrhages",
        "EX": "Hard exudates",
        "SE": "Soft exudates",
    }

    img_entries = []
    for split_folder in ("a. Training Set", "b. Testing Set"):
        for p in sorted((IDRID_SEG_DIR / "1. Original Images" / split_folder).glob("*.jpg")):
            img_entries.append((p.stem, split_folder, p))
    assert len(img_entries) == 81, f"Expected 81 IDRiD scans, got {len(img_entries)}"

    SIDE = 1024
    # Pre-extract Fix A, Fix B, Global features + exact masks for all 81 IDRiD scans
    records = []
    for scan_id, split_folder, img_path in img_entries:
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        sq, crop_arr = fov_tight_square_with_mapper(img_bgr, target_side=SIDE)
        rgb256 = cv2.cvtColor(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        loc_t = torch.from_numpy((rgb256 - MEAN) / STD).permute(2, 0, 1).unsqueeze(0).to(device)
        pred = locator(loc_t)[0].cpu().numpy()
        fx, fy, odx, ody = float(pred[0] * SIDE), float(pred[1] * SIDE), float(pred[2] * SIDE), float(pred[3] * SIDE)
        sq_can, fx_c, fy_c, odx_c, ody_c, fl = canonicalize_eye(sq, fx, fy, odx, ody)
        bg_can = ben_graham_normalize(sq_can)

        p_rgb, p_bg = extract_fixA_polar_crops(sq_can, bg_can, fx_c, fy_c, out_size=224)
        u_rgb, u_bg, u_boxes = extract_fixB_unmasked_crops(sq_can, bg_can, fx_c, fy_c, out_size=224)
        g_rgb = cv2.resize(sq_can, (224, 224), interpolation=cv2.INTER_AREA)
        g_bg = cv2.resize(bg_can, (224, 224), interpolation=cv2.INTER_AREA)

        all_imgs = p_rgb + p_bg + u_rgb + u_bg + [g_rgb, g_bg]
        batch_t = torch.stack([img_to_norm_tensor(im) for im in all_imgs]).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            fmap = backbone.features(batch_t)
            vecs = F.adaptive_avg_pool2d(F.relu(fmap, inplace=True), (1, 1)).flatten(1).float().cpu()

        p_feat = torch.cat([vecs[0:9], vecs[9:18]], dim=-1).unsqueeze(0)      # (1, 9, 2048)
        u_feat = torch.cat([vecs[18:27], vecs[27:36]], dim=-1).unsqueeze(0)   # (1, 9, 2048)
        g_feat = torch.cat([vecs[36:37], vecs[37:38]], dim=-1)                # (1, 2048)

        # Load & canonicalize lesion masks
        l_masks = {}
        any_m = np.zeros((SIDE, SIDE), dtype=bool)
        for lk, (sub, suf) in lesion_dirs.items():
            mp = IDRID_SEG_DIR / "2. All Segmentation Groundtruths" / split_folder / sub / f"{scan_id}_{suf}.tif"
            m = load_idrid_mask(mp)
            if m is not None:
                mc = crop_arr(m.astype(np.uint8), interp=cv2.INTER_NEAREST) > 0
                if fl:
                    mc = np.fliplr(mc)
            else:
                mc = np.zeros((SIDE, SIDE), dtype=bool)
            l_masks[lk] = mc
            any_m |= mc
        l_masks["ANY"] = any_m

        p_reg, fov = build_polar_region_masks(SIDE, fx_c, fy_c)
        u_reg, _ = build_unmasked_region_masks(SIDE, u_boxes)

        # Score each model on this scan
        for mname, (m_cls, states, kind) in models_dict.items():
            x_loc = p_feat if kind == "polar" else u_feat
            reg_masks = p_reg if kind == "polar" else u_reg
            img_p, sec_p = predict_ensemble(m_cls, states, x_loc, g_feat, device)
            sec_scores = sec_p[0]  # (9,)
            order = np.argsort(-sec_scores)
            top1 = order[0]
            top3 = set(order[:3].tolist())

            reg_areas = reg_masks.sum(axis=(1, 2)).astype(np.float64)
            fov_area = float(fov.sum())
            for lk in ("ANY", "MA", "HE", "EX", "SE"):
                lm = l_masks[lk] & fov
                tot_lesion = float(lm.sum())
                if tot_lesion == 0:
                    continue
                pos_regs = np.array([(reg_masks[k] & lm).any() for k in range(9)], dtype=bool)
                chance = float(pos_regs.mean())
                t1_hit = float(pos_regs[top1])
                t3_hit = float(any(pos_regs[k] for k in top3))
                # Area-adjusted coverage (exact NB 05 metric: lesion fraction in top1 minus area fraction of top1)
                lesion_frac_top1 = float((reg_masks[top1] & lm).sum()) / tot_lesion
                area_frac_top1 = reg_areas[top1] / max(fov_area, 1.0)
                records.append({
                    "scan_id": scan_id,
                    "model": mname,
                    "lesion": lk,
                    "lesion_label": lesion_labels[lk],
                    "dr_prob": float(img_p[0]),
                    "top1_hit": t1_hit,
                    "top3_hit": t3_hit,
                    "chance_top1": chance,
                    "hit_lift": t1_hit - chance,
                    "area_adjusted_coverage": lesion_frac_top1 - area_frac_top1,
                })

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "idrid_localization_per_scan.csv", index=False)

    # Compare directly against NB 05's saved Fixed 3x3 Tiles per-scan scores!
    nb05 = pd.read_csv(LOC_COMP_DIR / "paired_lesion_scores.csv")
    # Inspect NB05 lesion key naming
    tiles_df = nb05[nb05["layout"] == "tiles"].copy()
    key_map = {"ANY": "any", "MA": "MA", "HE": "HE", "EX": "EX", "SE": "SE"}
    # Detect actual key casing in nb05
    nb05_lesions = set(tiles_df["lesion"].unique())
    if "ANY" in nb05_lesions:
        key_map["ANY"] = "ANY"
    elif "any" in nb05_lesions:
        key_map["ANY"] = "any"
    elif "Any lesion" in nb05_lesions:
        key_map = lesion_labels

    rng = np.random.default_rng(42)
    draws = 5000
    rows = []
    for mname in models_dict.keys():
        mdf = df[df["model"] == mname]
        for lk, llabel in lesion_labels.items():
            sub_m = mdf[mdf["lesion"] == lk].set_index("scan_id")
            sub_t = tiles_df[tiles_df["lesion"] == key_map[lk]].set_index("scan_id")
            common = sub_m.index.intersection(sub_t.index)
            diff = (sub_m.loc[common, "hit_lift"] - sub_t.loc[common, "hit_lift"]).to_numpy()
            sample = rng.integers(len(common), size=(draws, len(common)))
            lo, hi = np.quantile(diff[sample].mean(axis=1), [0.025, 0.975])
            rows.append({
                "model": mname,
                "lesion": llabel,
                "positive_scans": len(common),
                "top1_hit_pct": 100.0 * sub_m.loc[common, "top1_hit"].mean(),
                "top3_hit_pct": 100.0 * sub_m.loc[common, "top3_hit"].mean(),
                "chance_top1_pct": 100.0 * sub_m.loc[common, "chance_top1"].mean(),
                "hit_lift_pct": 100.0 * sub_m.loc[common, "hit_lift"].mean(),
                "tiles_hit_lift_pct": 100.0 * sub_t.loc[common, "hit_lift"].mean(),
                "model_minus_tiles_lift_pp": 100.0 * diff.mean(),
                "lift_ci_low_pp": 100.0 * lo,
                "lift_ci_high_pp": 100.0 * hi,
                "area_adj_cov_pct": 100.0 * sub_m.loc[common, "area_adjusted_coverage"].mean(),
            })
    loc_summary = pd.DataFrame(rows)
    loc_summary.to_csv(OUT_DIR / "idrid_localization_summary.csv", index=False)
    return loc_summary


# ---------------------------------------------------------------------------
# 5. Messidor-2 In-Domain 5-Fold Stratified CV
# ---------------------------------------------------------------------------
def run_messidor2_5fold(model_cls, x_sec, x_glob, y_np, device, seeds=(7, 13, 21), epochs=40):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y_np), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_np)), y_np)):
        # Hold out 10% of train as val for checkpoint selection
        rng = np.random.default_rng(42 + fold)
        perm = tr_idx.copy()
        rng.shuffle(perm)
        n_v = max(20, int(0.12 * len(perm)))
        iv, it = perm[:n_v], perm[n_v:]
        probs, _, _ = train_5seeds_generic(
            model_cls, f"f{fold}",
            x_sec[it], x_glob[it], torch.tensor(y_np[it]),
            x_sec[iv], x_glob[iv], torch.tensor(y_np[iv]),
            x_sec[va_idx], x_glob[va_idx], torch.tensor(y_np[va_idx]),
            device, seeds=seeds, epochs=epochs,
        )
        oof[va_idx] = probs
    acc = ((oof >= 0.5) == y_np).mean() * 100.0
    auc = metrics.roc_auc_score(y_np, oof)
    kap = metrics.cohen_kappa_score(y_np, oof >= 0.5)
    return acc, auc, kap, oof


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # Load exact locked locator & frozen DenseNet-121
    ckpt = torch.load(LOCATOR_PATH, map_location=device, weights_only=False)
    locator = FoveaDiscLocator().to(device)
    locator.load_state_dict(ckpt["state"])
    locator.eval()

    backbone = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    # Load exact locked APTOS & Messidor-2 global features + splits
    aptos_ref = torch.load(REGION_DIR / "aptos_features.pt", weights_only=False, map_location="cpu")
    mess_ref = torch.load(REGION_DIR / "messidor2_features.pt", weights_only=False, map_location="cpu")

    # 1. Extract Fix A (Polar) & Fix B (Unmasked) features for APTOS (1024px) & Messidor-2 (512px)
    aptos_new = {}
    for split in ("train", "val", "test"):
        ids = aptos_ref[split]["ids"]
        paths = [APTOS_IMG_DIR / f"{sid}.png" for sid in ids]
        aptos_new[split] = extract_both_fixes(
            paths, side=1024, locator=locator, backbone=backbone, device=device,
            cache_path=OUT_DIR / f"aptos_{split}_fixed_etdrs_features.pt",
            tag=f"APTOS/{split}",
        )

    mess_ids = mess_ref["ids"]
    mess_paths = [MESSIDOR_IMG_DIR / sid for sid in mess_ids]
    mess_new = extract_both_fixes(
        mess_paths, side=512, locator=locator, backbone=backbone, device=device,
        cache_path=OUT_DIR / "messidor2_fixed_etdrs_features.pt",
        tag="Messidor-2",
    )

    # Load existing Fixed 3x3 Tile features (for fair Position-Aware 3x3 control!)
    tile_tr = torch.load(TILE_DIR / "aptos_train_tile_features.pt", weights_only=False, map_location="cpu")["features"]
    tile_va = torch.load(TILE_DIR / "aptos_val_tile_features.pt", weights_only=False, map_location="cpu")["features"]
    tile_te = torch.load(TILE_DIR / "aptos_test_tile_features.pt", weights_only=False, map_location="cpu")["features"]
    tile_m2 = torch.load(TILE_DIR / "messidor2_tile_features.pt", weights_only=False, map_location="cpu")["features"]

    def cat_dual_sec(t5d):
        return torch.cat([t5d[:, 0], t5d[:, 1]], dim=-1).float()

    def cat_dual_glob(d):
        return torch.cat([d["rgb_glob"], d["bg_glob"]], dim=-1).float()

    g_tr = cat_dual_glob(aptos_ref["train"])
    g_va = cat_dual_glob(aptos_ref["val"])
    g_te = cat_dual_glob(aptos_ref["test"])
    g_m2 = cat_dual_glob(mess_ref)

    y_tr, y_va, y_te = aptos_ref["train"]["y"], aptos_ref["val"]["y"], aptos_ref["test"]["y"]
    m2_stage = mess_ref["stage"].numpy()
    m2_any = (m2_stage >= 1).astype(int)
    m2_ref = (m2_stage >= 2).astype(int)

    # Load NB 04 saved Fixed 3x3 & Old Masked ETDRS predictions for exact paired bootstrap comparison!
    nb04_aptos = pd.read_csv(TILE_DIR / "aptos_paired_predictions.csv")
    nb04_m2 = pd.read_csv(TILE_DIR / "messidor2_paired_predictions.csv")
    # Align by scan_id
    m2_tile_ref_probs = nb04_m2.set_index("scan_id").loc[mess_ids, "fixed_tile_probability"].to_numpy()
    m2_old_etdrs_probs = nb04_m2.set_index("scan_id").loc[mess_ids, "regionpanel_probability"].to_numpy()

    # 2. Train all 5 models under IDENTICAL 5-seed protocol
    print("\n=== TRAINING 5-SEED MODELS (APTOS -> HELD-OUT + ZERO-SHOT MESSIDOR-2) ===", flush=True)
    experiments = [
        ("polar_etdrs", GlobalLocalMaxPoolMIL, "polar",
         cat_dual_sec(aptos_new["train"]["polar"]), cat_dual_sec(aptos_new["val"]["polar"]),
         cat_dual_sec(aptos_new["test"]["polar"]), cat_dual_sec(mess_new["polar"])),
        ("unmasked_etdrs", GlobalLocalMaxPoolMIL, "unmasked",
         cat_dual_sec(aptos_new["train"]["unmasked"]), cat_dual_sec(aptos_new["val"]["unmasked"]),
         cat_dual_sec(aptos_new["test"]["unmasked"]), cat_dual_sec(mess_new["unmasked"])),
        ("polar_etdrs_pos", PositionAwareGlobalLocalMIL, "polar",
         cat_dual_sec(aptos_new["train"]["polar"]), cat_dual_sec(aptos_new["val"]["polar"]),
         cat_dual_sec(aptos_new["test"]["polar"]), cat_dual_sec(mess_new["polar"])),
        ("unmasked_etdrs_pos", PositionAwareGlobalLocalMIL, "unmasked",
         cat_dual_sec(aptos_new["train"]["unmasked"]), cat_dual_sec(aptos_new["val"]["unmasked"]),
         cat_dual_sec(aptos_new["test"]["unmasked"]), cat_dual_sec(mess_new["unmasked"])),
        ("fixed_3x3_pos", PositionAwareGlobalLocalMIL, "tile",
         cat_dual_sec(tile_tr), cat_dual_sec(tile_va),
         cat_dual_sec(tile_te), cat_dual_sec(tile_m2)),
    ]

    summary_rows = []
    idrid_models = {}
    saved_states = {}

    # Add reference baselines from NB 04 right into the comparison table
    for ref_name, apt_col, m2_probs in [
        ("REF_old_masked_etdrs", "regionpanel_probability", m2_old_etdrs_probs),
        ("REF_fixed_3x3_tiles", "fixed_tile_probability", m2_tile_ref_probs),
    ]:
        apt_p = nb04_aptos.set_index("scan_id").loc[aptos_ref["test"]["ids"], apt_col].to_numpy()
        y_te_np = y_te.numpy()
        summary_rows.append({
            "model": ref_name,
            "aptos_acc_pct": 100.0 * ((apt_p >= 0.5) == y_te_np).mean(),
            "aptos_auroc": metrics.roc_auc_score(y_te_np, apt_p),
            "aptos_kappa": metrics.cohen_kappa_score(y_te_np, apt_p >= 0.5),
            "m2_ext_any_auroc": metrics.roc_auc_score(m2_any, m2_probs),
            "m2_ext_any_delta_vs_3x3": metrics.roc_auc_score(m2_any, m2_probs) - metrics.roc_auc_score(m2_any, m2_tile_ref_probs),
            "m2_ext_any_ci_lo": 0.0,
            "m2_ext_any_ci_hi": 0.0,
            "m2_ext_ref_auroc": metrics.roc_auc_score(m2_ref, m2_probs),
            "m2_ext_ref_delta_vs_3x3": metrics.roc_auc_score(m2_ref, m2_probs) - metrics.roc_auc_score(m2_ref, m2_tile_ref_probs),
            "m2_ext_ref_ci_lo": 0.0,
            "m2_ext_ref_ci_hi": 0.0,
        })

    for name, m_cls, kind, tr_s, va_s, te_s, m2_s in experiments:
        apt_p, seed_accs, states = train_5seeds_generic(
            m_cls, name, tr_s, g_tr, y_tr, va_s, g_va, y_va, te_s, g_te, y_te, device
        )
        m2_p, _ = predict_ensemble(m_cls, states, m2_s, g_m2, device)
        saved_states[name] = states
        if kind in ("polar", "unmasked"):
            idrid_models[name] = (m_cls, states, kind)

        d_any, lo_any, hi_any = paired_auc_bootstrap(m2_any, m2_p, m2_tile_ref_probs)
        d_ref, lo_ref, hi_ref = paired_auc_bootstrap(m2_ref, m2_p, m2_tile_ref_probs)
        y_te_np = y_te.numpy()
        row = {
            "model": name,
            "aptos_acc_pct": 100.0 * ((apt_p >= 0.5) == y_te_np).mean(),
            "aptos_auroc": metrics.roc_auc_score(y_te_np, apt_p),
            "aptos_kappa": metrics.cohen_kappa_score(y_te_np, apt_p >= 0.5),
            "m2_ext_any_auroc": metrics.roc_auc_score(m2_any, m2_p),
            "m2_ext_any_delta_vs_3x3": d_any,
            "m2_ext_any_ci_lo": lo_any,
            "m2_ext_any_ci_hi": hi_any,
            "m2_ext_ref_auroc": metrics.roc_auc_score(m2_ref, m2_p),
            "m2_ext_ref_delta_vs_3x3": d_ref,
            "m2_ext_ref_ci_lo": lo_ref,
            "m2_ext_ref_ci_hi": hi_ref,
        }
        summary_rows.append(row)
        print(f"     -> M2 Ext Any AUC={row['m2_ext_any_auroc']:.4f} (vs 3x3: {d_any:+.4f} [{lo_any:+.4f}, {hi_any:+.4f}]) | "
              f"Ref AUC={row['m2_ext_ref_auroc']:.4f} (vs 3x3: {d_ref:+.4f} [{lo_ref:+.4f}, {hi_ref:+.4f}])", flush=True)

    cls_df = pd.DataFrame(summary_rows)
    cls_df.to_csv(OUT_DIR / "classification_summary.csv", index=False)
    torch.save(saved_states, OUT_DIR / "trained_5seed_ensembles.pt")

    # 3. IDRiD Pixel-Level Lesion Localization (81 scans, paired bootstrap vs Fixed 3x3 Tiles)
    print("\n=== IDRiD PIXEL-LEVEL LESION LOCALIZATION (81 SCANS, VS FIXED 3x3 TILES) ===", flush=True)
    loc_df = evaluate_idrid_localization(idrid_models, locator, backbone, device)
    print(loc_df.to_string(index=False), flush=True)

    # 4. Messidor-2 In-Domain 5-Fold Stratified CV (Referable DR & Any DR)
    print("\n=== MESSIDOR-2 IN-DOMAIN 5-FOLD CV (REFERABLE DR & ANY DR) ===", flush=True)
    cv_rows = []
    for name, m_cls, m2_s in [
        ("fixed_3x3_tiles", GlobalLocalMaxPoolMIL, cat_dual_sec(tile_m2)),
        ("fixed_3x3_pos", PositionAwareGlobalLocalMIL, cat_dual_sec(tile_m2)),
        ("polar_etdrs", GlobalLocalMaxPoolMIL, cat_dual_sec(mess_new["polar"])),
        ("polar_etdrs_pos", PositionAwareGlobalLocalMIL, cat_dual_sec(mess_new["polar"])),
        ("unmasked_etdrs", GlobalLocalMaxPoolMIL, cat_dual_sec(mess_new["unmasked"])),
        ("unmasked_etdrs_pos", PositionAwareGlobalLocalMIL, cat_dual_sec(mess_new["unmasked"])),
    ]:
        for ep_name, y_ep in (("referable_dr", m2_ref), ("any_dr", m2_any)):
            acc, auc, kap, _ = run_messidor2_5fold(m_cls, m2_s, g_m2, y_ep, device, seeds=(7, 13, 21), epochs=40)
            cv_rows.append({"endpoint": ep_name, "model": name, "acc_pct": acc, "auroc": auc, "kappa": kap})
            print(f"  [{ep_name:12s} | {name:20s}] Acc={acc:.2f}% | AUROC={auc:.4f} | Kappa={kap:.4f}", flush=True)
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUT_DIR / "messidor2_in_domain_5fold_summary.csv", index=False)

    print("\n================ FINAL CLASSIFICATION SUMMARY ================")
    print(cls_df.to_string(index=False))
    print("\nALL DONE! Outputs saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
