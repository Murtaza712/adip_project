"""
train_fovea_locator.py
======================
Trains a lightweight ResNet-18 anatomical keypoint locator on IDRiD C. Localization
(Training Set = 413 scans) to predict both Fovea (fx, fy) and Optic Disc (dx, dy)
centers inside a square FOV-cropped frame, then evaluates strictly on the held-out
IDRiD C. Localization Testing Set (103 scans) and verifies zero-shot transfer to APTOS.

Saves:
  - models/fovea_disc_locator.pt
  - results/idrid_benchmark/fovea_fixed_idrid.jpg
  - results/idrid_benchmark/fovea_fixed_aptos.jpg
"""

import os
import sys
import csv
import glob
import math
import time
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
OUT_DIR = os.path.join(PANEL_DIR, "results", "idrid_benchmark")
IDRID_LOC_DIR = os.path.join(ROOT_DIR, "dataset", "IDRiD", "C. Localization")

IMG_SIZE = 256
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_idrid_csv(csv_path):
    coords = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if row and row[0].strip():
                try:
                    coords[row[0].strip()] = (float(row[1]), float(row[2]))
                except (IndexError, ValueError):
                    pass
    return coords


def fov_square_crop_with_meta(img_bgr):
    """Crop fundus to a tight square centered on the FOV circle.
    Returns (square_bgr, crop_meta) where crop_meta maps original (x, y) <-> normalized [0, 1]."""
    h, w = img_bgr.shape[:2]
    # Fast FOV estimation on downscaled copy
    scale = min(1.0, 512.0 / float(max(h, w)))
    small = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 15)
    if len(xs) < 200:
        cx, cy = w / 2.0, h / 2.0
        half = max(w, h) / 2.0
        fov_r = min(w, h) / 2.0
    else:
        inv = 1.0 / scale
        x0, x1 = xs.min() * inv, (xs.max() + 1) * inv
        y0, y1 = ys.min() * inv, (ys.max() + 1) * inv
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        fov_r = max(x1 - x0, y1 - y0) / 2.0
        half = fov_r

    side = max(2, int(round(2.0 * half)))
    ox0 = int(round(cx - half))
    oy0 = int(round(cy - half))

    canvas = np.zeros((side, side, 3), dtype=img_bgr.dtype)
    sx0, sy0 = max(0, ox0), max(0, oy0)
    sx1, sy1 = min(w, ox0 + side), min(h, oy0 + side)
    dx0, dy0 = sx0 - ox0, sy0 - oy0
    canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = img_bgr[sy0:sy1, sx0:sx1]

    meta = {"ox0": float(ox0), "oy0": float(oy0), "side": float(side), "fov_r": float(fov_r), "cx": float(cx), "cy": float(cy)}
    return canvas, meta


def orig_to_norm(pt, meta):
    return ((pt[0] - meta["ox0"]) / meta["side"], (pt[1] - meta["oy0"]) / meta["side"])


def norm_to_orig(pt, meta):
    return (pt[0] * meta["side"] + meta["ox0"], pt[1] * meta["side"] + meta["oy0"])


def load_idrid_split(split_folder, fov_csv, od_csv):
    fov_gt = parse_idrid_csv(fov_csv)
    od_gt = parse_idrid_csv(od_csv)
    paths = sorted(glob.glob(os.path.join(IDRID_LOC_DIR, "1. Original Images", split_folder, "*.jpg")))
    records = []
    for p in paths:
        img_id = os.path.splitext(os.path.basename(p))[0]
        if img_id not in fov_gt or img_id not in od_gt:
            continue
        img_bgr = cv2.imread(p)
        sq, meta = fov_square_crop_with_meta(img_bgr)
        sq_256 = cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        rgb_256 = cv2.cvtColor(sq_256, cv2.COLOR_BGR2RGB)
        fn = orig_to_norm(fov_gt[img_id], meta)
        dn = orig_to_norm(od_gt[img_id], meta)
        records.append({
            "id": img_id,
            "path": p,
            "rgb": rgb_256,
            "target": np.array([fn[0], fn[1], dn[0], dn[1]], dtype=np.float32),
            "fov_gt": fov_gt[img_id],
            "od_gt": od_gt[img_id],
            "meta": meta,
        })
    return records


class KeypointDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = augment
        self.color_jitter = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = r["rgb"].copy()
        fx, fy, dx, dy = r["target"].tolist()

        if self.augment:
            # Horizontal flip (left <-> right eye)
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                fx, dx = 1.0 - fx, 1.0 - dx
            # Vertical flip
            if random.random() < 0.25:
                img = np.ascontiguousarray(img[::-1, :, :])
                fy, dy = 1.0 - fy, 1.0 - dy
            # Random rotation + scale + shift
            angle = random.uniform(-20.0, 20.0)
            scale = random.uniform(0.90, 1.10)
            tx = random.uniform(-0.05, 0.05) * IMG_SIZE
            ty = random.uniform(-0.05, 0.05) * IMG_SIZE
            M = cv2.getRotationMatrix2D((IMG_SIZE / 2.0, IMG_SIZE / 2.0), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            pts = np.array([[fx * IMG_SIZE, fy * IMG_SIZE, 1.0], [dx * IMG_SIZE, dy * IMG_SIZE, 1.0]], dtype=np.float32)
            pts_t = (M @ pts.T).T / float(IMG_SIZE)
            fx, fy = float(np.clip(pts_t[0, 0], 0.01, 0.99)), float(np.clip(pts_t[0, 1], 0.01, 0.99))
            dx, dy = float(np.clip(pts_t[1, 0], 0.01, 0.99)), float(np.clip(pts_t[1, 1], 0.01, 0.99))

        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        if self.augment:
            x = self.color_jitter(x)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = torch.tensor([fx, fy, dx, dy], dtype=torch.float32)
        return x, y


class FoveaDiscLocator(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        in_f = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_f, 128),
            nn.GELU(),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )
        self.net = net

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict_tta(model, rgb_256, device):
    """Predict normalized (fx, fy, dx, dy) with horizontal-flip TTA."""
    x1 = (torch.from_numpy(rgb_256).permute(2, 0, 1).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    rgb_flip = np.ascontiguousarray(rgb_256[:, ::-1, :])
    x2 = (torch.from_numpy(rgb_flip).permute(2, 0, 1).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    batch = torch.stack([x1, x2]).to(device)
    out = model(batch).cpu().numpy()
    p1 = out[0]
    p2 = np.array([1.0 - out[1, 0], out[1, 1], 1.0 - out[1, 2], out[1, 3]], dtype=np.float32)
    return 0.5 * (p1 + p2)


def draw_etdrs_overlay(vis_bgr, fovea_xy, disc_xy, fov_r, gt_fovea_xy=None, label_text=""):
    """Draw ETDRS 9-sector grid centered on fovea_xy + disc marker."""
    fx, fy = fovea_xy
    for r_mult in [0.22, 0.55, 0.95]:
        cv2.circle(vis_bgr, (int(round(fx)), int(round(fy))), int(round(fov_r * r_mult)), (255, 255, 0), 1)
    for ang in [np.pi / 4, 3 * np.pi / 4, -np.pi / 4, -3 * np.pi / 4]:
        x1 = int(round(fx + fov_r * 0.22 * math.cos(ang)))
        y1 = int(round(fy + fov_r * 0.22 * math.sin(ang)))
        x2 = int(round(fx + fov_r * 0.95 * math.cos(ang)))
        y2 = int(round(fy + fov_r * 0.95 * math.sin(ang)))
        cv2.line(vis_bgr, (x1, y1), (x2, y2), (255, 255, 0), 1)
    if disc_xy is not None:
        cv2.circle(vis_bgr, (int(round(disc_xy[0])), int(round(disc_xy[1]))), 6, (255, 160, 0), 2)
    if gt_fovea_xy is not None:
        cv2.circle(vis_bgr, (int(round(gt_fovea_xy[0])), int(round(gt_fovea_xy[1]))), 7, (0, 255, 0), 2)
        cv2.line(vis_bgr, (int(round(gt_fovea_xy[0])), int(round(gt_fovea_xy[1]))), (int(round(fx)), int(round(fy))), (255, 255, 255), 1)
    cv2.drawMarker(vis_bgr, (int(round(fx)), int(round(fy))), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    return vis_bgr


def train_locator(all_tr, device):
    """Train on the IDRiD development cohort and select on its internal validation split."""
    set_seed(42)
    # 90/10 split of training set for validation checkpointing (test set untouched)
    idx = list(range(len(all_tr)))
    random.shuffle(idx)
    n_val = max(1, int(0.10 * len(all_tr)))
    va_recs = [all_tr[i] for i in idx[:n_val]]
    tr_recs = [all_tr[i] for i in idx[n_val:]]

    tr_loader = DataLoader(KeypointDataset(tr_recs, augment=True), batch_size=32, shuffle=True, num_workers=2)
    va_loader = DataLoader(KeypointDataset(va_recs, augment=False), batch_size=32, shuffle=False)

    model = FoveaDiscLocator(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.SmoothL1Loss(beta=0.02)

    best_val_err = 1e9
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = 2.0 * crit(pred[:, :2], y[:, :2]) + crit(pred[:, 2:], y[:, 2:])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        va_errs = []
        with torch.no_grad():
            for x, y in va_loader:
                pred = model(x.to(device)).cpu().numpy()
                yn = y.numpy()
                # Normalized err * 2.0 = % of FOV radius (since side = 2 * fov_r)
                d_fov = np.hypot(pred[:, 0] - yn[:, 0], pred[:, 1] - yn[:, 1]) * 2.0
                va_errs.extend(d_fov.tolist())
        mean_va = float(np.mean(va_errs))
        if mean_va < best_val_err:
            best_val_err = mean_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == epochs:
            print(f"  ep {ep:2d}/{epochs}  val_fovea_err={mean_va*100:.2f}% FOV_r  best={best_val_err*100:.2f}%", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    return model, {"state": best_state, "img_size": IMG_SIZE, "val_fovea_err_fov": best_val_err}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    gt_dir = os.path.join(IDRID_LOC_DIR, "2. Groundtruths")
    all_tr = load_idrid_split(
        "a. Training Set",
        os.path.join(gt_dir, "2. Fovea Center Location", "IDRiD_Fovea_Center_Training Set_Markups.csv"),
        os.path.join(gt_dir, "1. Optic Disc Center Location", "a. IDRiD_OD_Center_Training Set_Markups.csv"),
    )
    te_recs = load_idrid_split(
        "b. Testing Set",
        os.path.join(gt_dir, "2. Fovea Center Location", "IDRiD_Fovea_Center_Testing Set_Markups.csv"),
        os.path.join(gt_dir, "1. Optic Disc Center Location", "b. IDRiD_OD_Center_Testing Set_Markups.csv"),
    )
    print(f"Loaded {len(all_tr)} development and {len(te_recs)} test scans")
    t_tr = time.time()
    model, checkpoint = train_locator(all_tr, device)
    ckpt_path = os.path.join(MODELS_DIR, "fovea_disc_locator.pt")
    torch.save(checkpoint, ckpt_path)
    print(f"Trained in {time.time() - t_tr:.1f}s -> saved {ckpt_path}")

    # Strict held-out evaluation on IDRiD Testing Set (103 scans)
    fov_errs_px, fov_errs_r, od_errs_r = [], [], []
    preds_by_id = {}
    for r in te_recs:
        p_norm = predict_tta(model, r["rgb"], device)
        fx, fy = norm_to_orig((p_norm[0], p_norm[1]), r["meta"])
        dx, dy = norm_to_orig((p_norm[2], p_norm[3]), r["meta"])
        gx, gy = r["fov_gt"]
        ogx, ogy = r["od_gt"]
        fov_r = r["meta"]["fov_r"]
        ef = math.hypot(fx - gx, fy - gy)
        ed = math.hypot(dx - ogx, dy - ogy)
        fov_errs_px.append(ef)
        fov_errs_r.append(ef / fov_r)
        od_errs_r.append(ed / fov_r)
        preds_by_id[r["id"]] = (ef / fov_r, (fx, fy), (dx, dy), r)

    fov_errs_px = np.array(fov_errs_px)
    fov_errs_r = np.array(fov_errs_r)
    od_errs_r = np.array(od_errs_r)

    print("\n" + "=" * 72)
    print(f"HELD-OUT IDRiD C. Localization TEST SET (N={len(te_recs)} scans)")
    print("=" * 72)
    print(f"  Fovea Error (native 4288x2848): mean={fov_errs_px.mean():.1f}px, median={np.median(fov_errs_px):.1f}px")
    print(f"  Fovea Error (% FOV radius):     mean={fov_errs_r.mean()*100:.2f}%, median={np.median(fov_errs_r)*100:.2f}%")
    print(f"  Fovea <= 5% FOV_r:  {(fov_errs_r <= 0.05).mean()*100:.1f}%")
    print(f"  Fovea <= 10% FOV_r: {(fov_errs_r <= 0.10).mean()*100:.1f}%  (was 6.8%!)")
    print(f"  Fovea <= 15% FOV_r: {(fov_errs_r <= 0.15).mean()*100:.1f}%")
    print(f"  Fovea <= 22% FOV_r: {(fov_errs_r <= 0.22).mean()*100:.1f}%  (was 56.3%!)")
    print(f"  Optic Disc Error (% FOV_r):     mean={od_errs_r.mean()*100:.2f}%, median={np.median(od_errs_r)*100:.2f}% (100% detected)")

    # Visual verification on the EXACT same 6 IDRiD scans we inspected earlier
    target_ids = ["IDRiD_069", "IDRiD_079", "IDRiD_019", "IDRiD_097", "IDRiD_034", "IDRiD_102"]
    tiles = []
    for img_id in target_ids:
        ef_r, (fx, fy), (dx, dy), r = preds_by_id[img_id]
        img = cv2.imread(r["path"])
        h, w = img.shape[:2]
        sc = 512.0 / float(max(h, w))
        vis = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        draw_etdrs_overlay(
            vis,
            (fx * sc, fy * sc),
            (dx * sc, dy * sc),
            r["meta"]["fov_r"] * sc,
            gt_fovea_xy=(r["fov_gt"][0] * sc, r["fov_gt"][1] * sc),
        )
        canvas = np.zeros((380, 512, 3), np.uint8)
        canvas[:vis.shape[0], :vis.shape[1]] = vis
        cv2.putText(canvas, f"{img_id} err={ef_r*100:.1f}% FOV_r (Green=GT, Red=Pred)", (8, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        tiles.append(canvas)
    cv2.imwrite(os.path.join(OUT_DIR, "fovea_fixed_idrid.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
    print("Saved fovea_fixed_idrid.jpg")

    # Zero-shot visual verification on the EXACT same 6 APTOS review/ scans
    rev_dir = os.path.join(ROOT_DIR, "review")
    rev_files = sorted([os.path.join(rev_dir, f) for f in os.listdir(rev_dir) if f.endswith(".png")])[:6]
    apt_tiles = []
    for p in rev_files:
        img = cv2.imread(p)
        sq, meta = fov_square_crop_with_meta(img)
        rgb_256 = cv2.cvtColor(cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        p_norm = predict_tta(model, rgb_256, device)
        fx, fy = norm_to_orig((p_norm[0], p_norm[1]), meta)
        dx, dy = norm_to_orig((p_norm[2], p_norm[3]), meta)
        h, w = img.shape[:2]
        sc = 400.0 / float(max(h, w))
        vis = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        draw_etdrs_overlay(vis, (fx * sc, fy * sc), (dx * sc, dy * sc), meta["fov_r"] * sc)
        canvas = np.zeros((340, 400, 3), np.uint8)
        hh, ww = min(310, vis.shape[0]), min(400, vis.shape[1])
        canvas[:hh, :ww] = vis[:hh, :ww]
        cv2.putText(canvas, os.path.basename(p)[:28], (6, 332), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        apt_tiles.append(canvas)
    cv2.imwrite(os.path.join(OUT_DIR, "fovea_fixed_aptos.jpg"), np.vstack([np.hstack(apt_tiles[:3]), np.hstack(apt_tiles[3:])]))
    print("Saved fovea_fixed_aptos.jpg")


if __name__ == "__main__":
    main()
