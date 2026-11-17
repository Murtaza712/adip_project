"""
extract_odir_features.py
========================
Extracts DenseNet-121 feature embeddings from raw high-resolution ODIR-5K images:
  1. Global Stream: Whole image (224x224) -> 1024-D vector
  2. Local 9-Sector Stream: High-res optical sector crops (each 224x224) -> 9x1024-D tensor

Saves to:
  05_ODIR5K_HighRes_RegionPanel/models/odir_features_{split}.pt
"""

import os, sys, time, math
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def fast_extract_regions(img_bgr, out_size=224):
    """Fast anatomical ETDRS 9-sector extraction from raw high-resolution image."""
    h, w = img_bgr.shape[:2]
    scale = 0.25
    small = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    green_s = small[:, :, 1]

    fov_s = (gray_s > 15).astype(np.uint8)
    fov_s = cv2.erode(fov_s, np.ones((3, 3), np.uint8))
    ys, xs = np.where(fov_s > 0)
    if len(xs) == 0:
        f_cx, f_cy, f_r = w / 2, h / 2, min(w, h) / 2
    else:
        f_cx = float(xs.mean()) / scale
        f_cy = float(ys.mean()) / scale
        f_r = (float(max(xs.max() - xs.min(), ys.max() - ys.min())) / 2.0) / scale

    hs, ws = gray_s.shape
    yy_s, xx_s = np.mgrid[0:hs, 0:ws].astype(np.float32)
    scx, scy, scr = f_cx * scale, f_cy * scale, f_r * scale
    dist_s = np.sqrt((xx_s - scx) ** 2 + (yy_s - scy) ** 2)
    search_s = (dist_s < 0.60 * scr) & (fov_s > 0)

    if not search_s.any():
        fovea = (f_cx, f_cy)
    else:
        gblur = cv2.GaussianBlur(green_s, (15, 15), 0)
        thr = np.percentile(gblur[search_s], 28)
        dark = ((gblur < thr) & search_s).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n, _, stats, cents = cv2.connectedComponentsWithStats(dark)
        best_score, best = 0.0, (scx, scy)
        for i in range(1, n):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < 5:
                continue
            cx, cy = cents[i]
            dist = math.hypot(cx - scx, cy - scy)
            score = area / (1.0 + dist / max(scr, 1.0))
            if score > best_score:
                best_score, best = score, (cx, cy)
        fovea = (best[0] / scale, best[1] / scale)

    r1, r2, r3 = f_r * 0.22, f_r * 0.55, f_r * 0.95
    ang_s = np.arctan2(yy_s - scy, xx_s - scx)
    quad_s = {
        "N": (ang_s <= -np.pi / 4) & (ang_s > -3 * np.pi / 4),
        "E": np.abs(ang_s) < np.pi / 4,
        "S": (ang_s >= np.pi / 4) & (ang_s < 3 * np.pi / 4),
        "W": np.abs(ang_s) >= 3 * np.pi / 4,
    }
    sectors_s = [(dist_s <= scr * 0.22) & (fov_s > 0)]
    for q in ["N", "E", "S", "W"]:
        sectors_s.append(quad_s[q] & (dist_s > scr * 0.22) & (dist_s <= scr * 0.55) & (fov_s > 0))
    for q in ["N", "E", "S", "W"]:
        sectors_s.append(quad_s[q] & (dist_s > scr * 0.55) & (dist_s <= scr * 0.95) & (fov_s > 0))

    crops = []
    inv_scale = 1.0 / scale
    for m_s in sectors_s:
        if m_s.sum() < 4:
            crops.append(np.zeros((out_size, out_size, 3), dtype=np.uint8))
            continue
        ys_b, xs_b = np.where(m_s)
        r0 = max(0, int(ys_b.min() * inv_scale))
        r1 = min(h, int(ys_b.max() * inv_scale) + 1)
        c0 = max(0, int(xs_b.min() * inv_scale))
        c1 = min(w, int(xs_b.max() * inv_scale) + 1)

        crop_hr = img_bgr[r0:r1, c0:c1].copy()
        ch, cw = crop_hr.shape[:2]
        side = max(ch, cw)
        pad_y = (side - ch) // 2
        pad_x = (side - cw) // 2
        crop_sq = np.pad(crop_hr, ((pad_y, side - ch - pad_y), (pad_x, side - cw - pad_x), (0, 0)),
                         mode="constant", constant_values=0)
        crops.append(cv2.resize(crop_sq, (out_size, out_size), interpolation=cv2.INTER_AREA))

    # Also extract whole image resized to out_size
    img_sq_side = max(h, w)
    pad_y = (img_sq_side - h) // 2
    pad_x = (img_sq_side - w) // 2
    img_sq = np.pad(img_bgr, ((pad_y, img_sq_side - h - pad_y), (pad_x, img_sq_side - w - pad_x), (0, 0)),
                    mode="constant", constant_values=0)
    glob_img = cv2.resize(img_sq, (out_size, out_size), interpolation=cv2.INTER_AREA)

    return crops, glob_img


def load_backbone(device):
    m = models.densenet121(weights="IMAGENET1K_V1")
    m.eval()
    feat_net = m.features
    feat_net.eval()
    for p in feat_net.parameters():
        p.requires_grad = False
    return feat_net.to(device)


def extract_split(split_name, df, backbone, device):
    out_path = os.path.join(MODELS_DIR, f"odir_features_{split_name}.pt")
    if os.path.exists(out_path):
        print(f"[{split_name}] Features already exist at {out_path}, skipping.")
        return torch.load(out_path, weights_only=False)

    print(f"\n=== Extracting {split_name} ({len(df)} images) ===")
    t0 = time.time()
    glob_feats = []
    loc_feats = []
    stages = []
    bin_labels = []
    filenames = []

    for i, (_, row) in enumerate(df.iterrows()):
        p = row["filepath"]
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            print(f"Warning: could not read {p}")
            continue

        crops, glob_img = fast_extract_regions(img_bgr, out_size=224)

        # Batch 1 global + 9 sector crops = 10 images through DenseNet-121
        imgs = [glob_img] + crops
        tensors = []
        for im_b in imgs:
            im_rgb = cv2.cvtColor(im_b, cv2.COLOR_BGR2RGB)
            tensors.append(eval_transform(im_rgb))
        batch = torch.stack(tensors).to(device)  # (10, 3, 224, 224)

        with torch.no_grad():
            f_maps = backbone(batch)
            pooled = F.adaptive_avg_pool2d(f_maps, (1, 1)).flatten(1).cpu()  # (10, 1024)

        glob_feats.append(pooled[0])           # (1024,)
        loc_feats.append(pooled[1:])           # (9, 1024)
        st = int(row["stage"])
        stages.append(st)
        bin_labels.append(1 if st > 0 else 0)
        filenames.append(row["filename"])

        if (i + 1) % 100 == 0 or (i + 1) == len(df):
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            print(f"  [{split_name}] {i+1}/{len(df)} images processed ({rate:.1f} img/s)", flush=True)

    result = {
        "x_glob": torch.stack(glob_feats).float(),
        "x_loc": torch.stack(loc_feats).float(),
        "y_stage": torch.tensor(stages, dtype=torch.long),
        "y_bin": torch.tensor(bin_labels, dtype=torch.float32),
        "filenames": filenames,
        "elapsed_sec": time.time() - t0,
    }

    torch.save(result, out_path)
    print(f"Saved {len(glob_feats)} records to {out_path} in {result['elapsed_sec']:.1f}s.")
    return result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    backbone = load_backbone(device)

    for split in ["val", "test", "train"]:
        csv_p = os.path.join(MODELS_DIR, f"odir_{split}_split.csv")
        df = pd.read_csv(csv_p)
        extract_split(split, df, backbone, device)


if __name__ == "__main__":
    main()
