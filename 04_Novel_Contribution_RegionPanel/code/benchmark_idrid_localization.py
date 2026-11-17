"""
benchmark_idrid_localization.py
===============================
Quantitative benchmark of the Region-Panel ETDRS pipeline on the IDRiD dataset:
  1. Fovea & Optic Disc Localization Error on IDRiD C. Localization (516 scans).
  2. Per-Sector Lesion Localization (Pointing Game Hit Rate, Top-3 Hit Rate,
     Sector AUROC, and DR Screening Sensitivity) on IDRiD A. Segmentation (81 scans)
     with pixel-level masks for MA, HE, EX, and SE.
  3. Saves visual GT-vs-Prediction overlay figures to results/idrid_benchmark/.
"""

import os
import sys
import csv
import glob
import math
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from sklearn import metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
OUT_DIR = os.path.join(PANEL_DIR, "results", "idrid_benchmark")
IDRID_DIR = os.path.join(ROOT_DIR, "dataset", "IDRiD")

os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)

from etdrs_grid import (
    SECTOR_NAMES,
    fov_mask,
    green_channel,
    find_disc,
    find_fovea,
    _sector_geometry,
    extract_sector_crops,
)
from train_mil import AttentionMIL


class SectorHead(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GlobalLocalMaxPoolMIL(nn.Module):
    """Exact architecture from 03_mil_training_and_evaluation.ipynb."""

    def __init__(self, in_dim=1024, hidden=256, dropout=0.2):
        super().__init__()
        self.sec_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.glob_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.sec_cls = nn.Linear(hidden, 1)
        self.glob_cls = nn.Linear(hidden, 1)
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_sec, x_glob):
        h_sec = self.sec_enc(x_sec)
        sec_logits = self.sec_cls(h_sec).squeeze(-1)
        z_sec, _ = h_sec.max(dim=1)
        logit_local = self.sec_cls(z_sec).squeeze(-1)
        h_glob = self.glob_enc(x_glob)
        logit_global = self.glob_cls(h_glob).squeeze(-1)
        w = torch.sigmoid(self.alpha)
        logit = (1.0 - w) * logit_global + w * logit_local
        return logit, sec_logits


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_densenet_backbone(device):
    m = models.densenet121(weights="IMAGENET1K_V1")
    m.eval()
    feat_net = m.features
    feat_net.eval()
    for p in feat_net.parameters():
        p.requires_grad = False
    return feat_net.to(device)


def parse_idrid_coord_csv(csv_path):
    coords = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row or not row[0].strip():
                continue
            img_id = row[0].strip()
            try:
                x = float(row[1].strip())
                y = float(row[2].strip())
            except (IndexError, ValueError):
                continue
            coords[img_id] = (x, y)
    return coords


def run_etdrs_scaled(img_bgr, work_max_dim=512):
    """Run etdrs_grid localization at a standardized working resolution,
    then extract 9 high-res crops from the original image."""
    h, w = img_bgr.shape[:2]
    scale = work_max_dim / float(max(h, w))
    ws, hs = int(round(w * scale)), int(round(h * scale))
    small = cv2.resize(img_bgr, (ws, hs), interpolation=cv2.INTER_AREA)

    gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    green_s = green_channel(small)
    fov_s, (f_cx_s, f_cy_s, f_r_s) = fov_mask(gray_s)
    disc_x_s, disc_y_s, disc_d_s, disc_ok = find_disc(green_s, fov_s)
    fov_fx_s, fov_fy_s = find_fovea(green_s, fov_s, f_cx_s, f_cy_s, f_r_s)

    r1_s, r2_s, r3_s = f_r_s * 0.22, f_r_s * 0.55, f_r_s * 0.95
    sectors_s = _sector_geometry(small.shape, (fov_fx_s, fov_fy_s), r1_s, r2_s, r3_s, fov_s)

    # Extract crops from native high-res image using scaled bounding boxes of sectors_s
    inv_scale = 1.0 / scale
    crops = []
    for m_s in sectors_s:
        if m_s.sum() < 4:
            crops.append(np.zeros((224, 224, 3), dtype=np.uint8))
            continue
        ys_b, xs_b = np.where(m_s)
        r0 = max(0, int(ys_b.min() * inv_scale))
        r1 = min(h, int((ys_b.max() + 1) * inv_scale))
        c0 = max(0, int(xs_b.min() * inv_scale))
        c1 = min(w, int((xs_b.max() + 1) * inv_scale))

        crop_hr = img_bgr[r0:r1, c0:c1].copy()
        m_hr = cv2.resize(
            m_s[ys_b.min():ys_b.max() + 1, xs_b.min():xs_b.max() + 1].astype(np.uint8),
            (c1 - c0, r1 - r0),
            interpolation=cv2.INTER_NEAREST,
        )
        crop_hr = crop_hr * m_hr[:, :, None]
        ch, cw = crop_hr.shape[:2]
        side = max(ch, cw)
        pad_y = (side - ch) // 2
        pad_x = (side - cw) // 2
        crop_sq = np.pad(
            crop_hr,
            ((pad_y, side - ch - pad_y), (pad_x, side - cw - pad_x), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        crops.append(cv2.resize(crop_sq, (224, 224), interpolation=cv2.INTER_AREA))

    meta = {
        "fovea_orig": (fov_fx_s * inv_scale, fov_fy_s * inv_scale),
        "fov_orig": (f_cx_s * inv_scale, f_cy_s * inv_scale, f_r_s * inv_scale),
        "disc_orig": None if not disc_ok else (disc_x_s * inv_scale, disc_y_s * inv_scale, disc_d_s * inv_scale),
        "small_shape": (hs, ws),
        "scale": scale,
    }
    return crops, sectors_s, small, meta


def benchmark_c_localization():
    print("=" * 72)
    print("PART 1: IDRiD C. Localization (516 scans: Fovea & Optic Disc)")
    print("=" * 72)
    loc_dir = os.path.join(IDRID_DIR, "C. Localization")
    gt_dir = os.path.join(loc_dir, "2. Groundtruths")

    fovea_gt = {}
    fovea_gt.update(parse_idrid_coord_csv(os.path.join(gt_dir, "2. Fovea Center Location", "IDRiD_Fovea_Center_Training Set_Markups.csv")))
    fovea_gt.update(parse_idrid_coord_csv(os.path.join(gt_dir, "2. Fovea Center Location", "IDRiD_Fovea_Center_Testing Set_Markups.csv")))

    od_gt = {}
    od_gt.update(parse_idrid_coord_csv(os.path.join(gt_dir, "1. Optic Disc Center Location", "a. IDRiD_OD_Center_Training Set_Markups.csv")))
    od_gt.update(parse_idrid_coord_csv(os.path.join(gt_dir, "1. Optic Disc Center Location", "b. IDRiD_OD_Center_Testing Set_Markups.csv")))

    img_paths = sorted(
        glob.glob(os.path.join(loc_dir, "1. Original Images", "a. Training Set", "*.jpg"))
        + glob.glob(os.path.join(loc_dir, "1. Original Images", "b. Testing Set", "*.jpg"))
    )

    fovea_errs_px = []
    fovea_errs_fov = []
    od_errs_px = []
    od_errs_fov = []
    od_detected = 0

    t0 = time.time()
    for i, p in enumerate(img_paths):
        img_id = os.path.splitext(os.path.basename(p))[0]
        img_bgr = cv2.imread(p)
        h, w = img_bgr.shape[:2]
        scale = 512.0 / float(max(h, w))
        small = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        green_s = green_channel(small)
        fov_s, (f_cx_s, f_cy_s, f_r_s) = fov_mask(gray_s)
        disc_x_s, disc_y_s, _, disc_ok = find_disc(green_s, fov_s)
        fx_s, fy_s = find_fovea(green_s, fov_s, f_cx_s, f_cy_s, f_r_s)

        inv = 1.0 / scale
        fx, fy = fx_s * inv, fy_s * inv
        f_r = f_r_s * inv

        if img_id in fovea_gt:
            gx, gy = fovea_gt[img_id]
            err = math.hypot(fx - gx, fy - gy)
            fovea_errs_px.append(err)
            fovea_errs_fov.append(err / f_r)

        if img_id in od_gt and disc_ok:
            od_detected += 1
            gx, gy = od_gt[img_id]
            err_od = math.hypot(disc_x_s * inv - gx, disc_y_s * inv - gy)
            od_errs_px.append(err_od)
            od_errs_fov.append(err_od / f_r)

    fovea_errs_px = np.array(fovea_errs_px)
    fovea_errs_fov = np.array(fovea_errs_fov)
    od_errs_px = np.array(od_errs_px)
    od_errs_fov = np.array(od_errs_fov)

    print(f"Evaluated {len(fovea_errs_px)} scans in {time.time() - t0:.1f}s")
    print(f"  Fovea Euclidean Error (native 4288x2848): mean={fovea_errs_px.mean():.1f}px, median={np.median(fovea_errs_px):.1f}px")
    print(f"  Fovea Error (% of FOV radius):          mean={fovea_errs_fov.mean()*100:.2f}%, median={np.median(fovea_errs_fov)*100:.2f}%")
    print(f"  Fovea within <=10% FOV_r: {(fovea_errs_fov <= 0.10).mean()*100:.1f}% | <=15% FOV_r: {(fovea_errs_fov <= 0.15).mean()*100:.1f}% | <=22% (central circle): {(fovea_errs_fov <= 0.22).mean()*100:.1f}%")
    print(f"  Optic Disc detection rate: {od_detected}/{len(img_paths)} ({od_detected/len(img_paths)*100:.1f}%)")
    if len(od_errs_fov) > 0:
        print(f"  Optic Disc Error (when detected):       mean={od_errs_fov.mean()*100:.2f}% FOV_r, median={np.median(od_errs_fov)*100:.2f}% FOV_r")


def load_binary_mask_resized(mask_path, target_hw):
    if not os.path.exists(mask_path):
        return None
    im = Image.open(mask_path)
    arr = (np.array(im) > 0).astype(np.uint8)
    if arr.ndim == 3:
        arr = (arr.max(axis=2) > 0).astype(np.uint8)
    th, tw = target_hw
    return cv2.resize(arr, (tw, th), interpolation=cv2.INTER_NEAREST) > 0


@torch.no_grad()
def extract_densenet_feats(backbone, img_bgr, crops, device):
    pil_crops = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
    pil_glob = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    batch = torch.stack([EVAL_TRANSFORM(p) for p in pil_crops] + [EVAL_TRANSFORM(pil_glob)]).to(device)
    f = backbone(batch)
    f = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
    return f[:9].unsqueeze(0), f[9].unsqueeze(0)


def eval_sector_scores(name, scores_list, gt_masks_per_img, lesion_names):
    """scores_list: (N, 9) array of per-sector lesion/DR scores."""
    scores = np.array(scores_list)
    N = len(scores)
    print(f"\n--- {name} ---")
    for lname in lesion_names:
        gt_mat = np.array([g[lname] for g in gt_masks_per_img])  # (N, 9) bool
        has_lesion_img = gt_mat.any(axis=1)
        sub_scores = scores[has_lesion_img]
        sub_gt = gt_mat[has_lesion_img]
        n_sub = len(sub_scores)

        top1 = sub_scores.argmax(axis=1)
        top1_hit = np.mean([sub_gt[i, top1[i]] for i in range(n_sub)]) * 100.0

        top3 = np.argsort(sub_scores, axis=1)[:, -3:]
        top3_hit = np.mean([sub_gt[i, top3[i]].any() for i in range(n_sub)]) * 100.0
        top3_recall = np.mean([sub_gt[i, top3[i]].sum() / sub_gt[i].sum() for i in range(n_sub)]) * 100.0

        rand_top1 = sub_gt.mean() * 100.0
        auroc = metrics.roc_auc_score(sub_gt.ravel().astype(int), sub_scores.ravel())

        print(
            f"  [{lname:10s} n={n_sub:2d}]  "
            f"Top-1 Hit: {top1_hit:5.1f}% (rand {rand_top1:4.1f}%) | "
            f"Top-3 Hit: {top3_hit:5.1f}% | "
            f"Top-3 Sector Recall: {top3_recall:5.1f}% | "
            f"Sector AUROC: {auroc:.4f}"
        )


def save_overlay_figure(img_id, small_bgr, sectors_s, lesion_masks_s, meta, sec_logits, prob_dr, out_path):
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    hs, ws = small_rgb.shape[:2]

    # Left panel: GT lesions + predicted fovea
    gt_vis = small_rgb.copy().astype(np.float32)
    colors = {
        "MA": np.array([0, 255, 255], dtype=np.float32),
        "HE": np.array([255, 60, 60], dtype=np.float32),
        "EX": np.array([255, 230, 0], dtype=np.float32),
        "SE": np.array([80, 255, 80], dtype=np.float32),
    }
    for k, col in colors.items():
        m = lesion_masks_s.get(k)
        if m is not None and m.any():
            m_dil = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            gt_vis[m_dil] = 0.25 * gt_vis[m_dil] + 0.75 * col

    # Right panel: Predicted per-sector probability heatmap
    sec_probs = 1.0 / (1.0 + np.exp(-sec_logits))
    heat_vis = small_rgb.copy().astype(np.float32)
    cmap = plt.get_cmap("inferno")
    for s_idx, m_s in enumerate(sectors_s):
        p_norm = float(np.clip(sec_probs[s_idx], 0.0, 1.0))
        rgb_col = np.array(cmap(p_norm)[:3]) * 255.0
        heat_vis[m_s] = 0.58 * heat_vis[m_s] + 0.42 * rgb_col

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].imshow(gt_vis.astype(np.uint8))
    fx = meta["fovea_orig"][0] * meta["scale"]
    fy = meta["fovea_orig"][1] * meta["scale"]
    axes[0].plot(fx, fy, "w+", markersize=10, markeredgewidth=2, label="Pred Fovea")
    axes[0].set_title(f"{img_id} — GT Lesions (MA=cyan, HE=red, EX=yellow, SE=green)")
    axes[0].axis("off")

    axes[1].imshow(heat_vis.astype(np.uint8))
    top_s = int(np.argmax(sec_logits))
    axes[1].set_title(f"Region-Panel Sector Evidence (DR prob={prob_dr:.3f}, Top={SECTOR_NAMES[top_s]})")
    for s_idx, m_s in enumerate(sectors_s):
        if m_s.any():
            ys, xs = np.where(m_s)
            axes[1].text(
                float(xs.mean()), float(ys.mean()),
                f"{SECTOR_NAMES[s_idx]}\n{sec_probs[s_idx]:.2f}",
                color="white", fontsize=7, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, lw=0),
            )
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def benchmark_a_segmentation(device):
    print("\n" + "=" * 72)
    print("PART 2: IDRiD A. Segmentation (81 scans: Per-Sector Lesion Localization)")
    print("=" * 72)
    seg_dir = os.path.join(IDRID_DIR, "A. Segmentation")
    splits = [
        ("a. Training Set", sorted(glob.glob(os.path.join(seg_dir, "1. Original Images", "a. Training Set", "*.jpg")))),
        ("b. Testing Set", sorted(glob.glob(os.path.join(seg_dir, "1. Original Images", "b. Testing Set", "*.jpg")))),
    ]

    backbone = load_densenet_backbone(device)

    gl_model = GlobalLocalMaxPoolMIL().to(device)
    gl_ckpt = torch.load(os.path.join(MODELS_DIR, "mil_global_local_max.pt"), weights_only=False, map_location=device)
    gl_model.load_state_dict(gl_ckpt["state"])
    gl_model.eval()

    attn_model = AttentionMIL().to(device)
    attn_ckpt = torch.load(os.path.join(MODELS_DIR, "mil_attention.pt"), weights_only=False, map_location=device)
    attn_model.load_state_dict(attn_ckpt["state"])
    attn_model.eval()

    panel_heads = []
    for s in range(9):
        h_mod = SectorHead().to(device)
        p_path = os.path.join(MODELS_DIR, f"panel_head_{s:02d}_{SECTOR_NAMES[s]}.pt")
        h_mod.load_state_dict(torch.load(p_path, weights_only=False, map_location=device))
        h_mod.eval()
        panel_heads.append(h_mod)

    lesion_folders = {
        "MA": ("1. Microaneurysms", "_MA.tif"),
        "HE": ("2. Haemorrhages", "_HE.tif"),
        "EX": ("3. Hard Exudates", "_EX.tif"),
        "SE": ("4. Soft Exudates", "_SE.tif"),
    }

    gl_scores, attn_scores, panel_scores = [], [], []
    gl_dr_probs, attn_dr_probs, panel_max_probs = [], [], []
    gt_masks_per_img = []
    sample_vis_ids = {"IDRiD_01", "IDRiD_02", "IDRiD_55", "IDRiD_56"}

    t0 = time.time()
    total_imgs = sum(len(x[1]) for x in splits)
    done = 0
    for split_sub, paths in splits:
        gt_base = os.path.join(seg_dir, "2. All Segmentation Groundtruths", split_sub)
        for p in paths:
            img_id = os.path.splitext(os.path.basename(p))[0]
            img_bgr = cv2.imread(p)
            crops, sectors_s, small_bgr, meta = run_etdrs_scaled(img_bgr, work_max_dim=512)
            hs, ws = meta["small_shape"]

            lesion_masks_s = {}
            any_mask_s = np.zeros((hs, ws), dtype=bool)
            for lkey, (lfolder, lsuf) in lesion_folders.items():
                m_path = os.path.join(gt_base, lfolder, f"{img_id}{lsuf}")
                m = load_binary_mask_resized(m_path, (hs, ws))
                lesion_masks_s[lkey] = m
                if m is not None:
                    any_mask_s |= m
            lesion_masks_s["ANY"] = any_mask_s

            gt_sec = {}
            for lkey in ["ANY", "MA", "HE", "EX", "SE"]:
                m = lesion_masks_s[lkey]
                if m is None:
                    gt_sec[lkey] = np.zeros(9, dtype=bool)
                else:
                    gt_sec[lkey] = np.array([(m & sec_m).any() for sec_m in sectors_s], dtype=bool)
            gt_masks_per_img.append(gt_sec)

            x_sec, x_glob = extract_densenet_feats(backbone, img_bgr, crops, device)
            with torch.no_grad():
                logit_gl, sec_logits_gl = gl_model(x_sec, x_glob)
                prob_gl = float(torch.sigmoid(logit_gl).item())
                sec_l_gl = sec_logits_gl.squeeze(0).cpu().numpy()

                logit_at, attn_w = attn_model(x_sec)
                prob_at = float(torch.sigmoid(logit_at).item())
                sec_a = attn_w.squeeze(0).cpu().numpy()

                p_logits = np.array([
                    float(torch.sigmoid(panel_heads[s](x_sec[:, s])).item()) for s in range(9)
                ])

            gl_scores.append(sec_l_gl)
            attn_scores.append(sec_a)
            panel_scores.append(p_logits)
            gl_dr_probs.append(prob_gl)
            attn_dr_probs.append(prob_at)
            panel_max_probs.append(float(p_logits.max()))

            if img_id in sample_vis_ids:
                save_overlay_figure(
                    img_id, small_bgr, sectors_s, lesion_masks_s, meta,
                    sec_l_gl, prob_gl, os.path.join(OUT_DIR, f"{img_id}_localization.png"),
                )

            done += 1
            if done % 20 == 0 or done == total_imgs:
                print(f"  Processed {done}/{total_imgs} images...", flush=True)

    print(f"Completed in {time.time() - t0:.1f}s")
    print(f"\nZero-Shot Image-Level DR Screening Sensitivity on IDRiD (all 81 scans have DR lesions):")
    print(f"  GlobalLocalMaxPoolMIL (p>=0.5): {(np.array(gl_dr_probs) >= 0.5).mean()*100:.2f}% ({sum(p>=0.5 for p in gl_dr_probs)}/{total_imgs})")
    print(f"  AttentionMIL (p>=0.5):          {(np.array(attn_dr_probs) >= 0.5).mean()*100:.2f}% ({sum(p>=0.5 for p in attn_dr_probs)}/{total_imgs})")
    print(f"  9-Sector Panel Max (p>=0.5):    {(np.array(panel_max_probs) >= 0.5).mean()*100:.2f}% ({sum(p>=0.5 for p in panel_max_probs)}/{total_imgs})")

    eval_sector_scores("GlobalLocalMaxPoolMIL (sec_logits)", gl_scores, gt_masks_per_img, ["ANY", "MA", "HE", "EX", "SE"])
    eval_sector_scores("AttentionMIL (gated attention weights)", attn_scores, gt_masks_per_img, ["ANY", "MA", "HE", "EX", "SE"])
    eval_sector_scores("9-Sector Independent Panel (per-sector probs)", panel_scores, gt_masks_per_img, ["ANY", "MA", "HE", "EX", "SE"])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    benchmark_c_localization()
    benchmark_a_segmentation(device)
    print(f"\nVisual overlays saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
