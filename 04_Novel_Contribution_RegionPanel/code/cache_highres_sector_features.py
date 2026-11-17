"""
cache_highres_sector_features.py
================================
Extracts high-resolution ETDRS 9-sector features directly from the raw
uncompressed camera scans in aptos2019-blindness-detection.zip (in-memory streaming).

Saves to:
  04_Novel_Contribution_RegionPanel/models/sector_features_highres_{split}.pt
"""

import os, sys, time, zipfile, csv
import cv2, numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLITS_DIR = os.path.join(ROOT, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
ZIP_PATH = os.path.expanduser("~/Downloads/aptos2019-blindness-detection.zip")

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def fast_extract_regions(img_bgr, out_size=224):
    """Extracts 9 ETDRS sector optical crops from native camera resolution."""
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
        fx_s, fy_s = scx, scy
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
            dist = np.hypot(cx - scx, cy - scy)
            score = area / (1.0 + dist / max(scr, 1.0))
            if score > best_score:
                best_score, best = score, (cx, cy)
        fx_s, fy_s = float(best[0]), float(best[1])

    dist_f = np.sqrt((xx_s - fx_s) ** 2 + (yy_s - fy_s) ** 2)
    ang_s = np.arctan2(yy_s - fy_s, xx_s - fx_s)
    quad_s = {
        "N": (ang_s <= -np.pi / 4) & (ang_s > -3 * np.pi / 4),
        "E": np.abs(ang_s) < np.pi / 4,
        "S": (ang_s >= np.pi / 4) & (ang_s < 3 * np.pi / 4),
        "W": np.abs(ang_s) >= 3 * np.pi / 4,
    }
    sectors_s = [(dist_f <= scr * 0.22) & (fov_s > 0)]
    for q in ["N", "E", "S", "W"]:
        sectors_s.append(quad_s[q] & (dist_f > scr * 0.22) & (dist_f <= scr * 0.55) & (fov_s > 0))
    for q in ["N", "E", "S", "W"]:
        sectors_s.append(quad_s[q] & (dist_f > scr * 0.55) & (dist_f <= scr * 0.95) & (fov_s > 0))

    crops = []
    inv_scale = 1.0 / scale
    for m_s in sectors_s:
        if m_s.sum() < 4:
            crops.append(np.zeros((out_size, out_size, 3), dtype=np.uint8))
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
        crop_sq = np.pad(crop_hr, ((pad_y, side - ch - pad_y), (pad_x, side - cw - pad_x), (0, 0)),
                         mode="constant", constant_values=0)
        crops.append(cv2.resize(crop_sq, (out_size, out_size), interpolation=cv2.INTER_AREA))

    return crops


def load_backbone(device):
    m = models.densenet121(weights="IMAGENET1K_V1")
    m.eval()
    feat_net = m.features
    feat_net.eval()
    for p in feat_net.parameters():
        p.requires_grad = False
    return feat_net.to(device)


def cache_split(split_name, zf, backbone, device):
    csv_path = os.path.join(SPLITS_DIR, f"aptos_{split_name}_split.csv")
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    out_path = os.path.join(MODELS_DIR, f"sector_features_highres_{split_name}.pt")
    if os.path.exists(out_path):
        print(f"[{split_name}] Already cached at {out_path}, skipping.")
        return

    print(f"\n=== Caching High-Res {split_name} ({len(rows)} images) ===")
    records = []
    t0 = time.time()

    for i, row in enumerate(rows):
        id_code = row["id_code"]
        zip_img_name = f"train_images/{id_code}.png"
        raw_bytes = zf.read(zip_img_name)
        img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)

        crops = fast_extract_regions(img_bgr, out_size=224)

        tensors = []
        for c in crops:
            c_rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            tensors.append(eval_transform(c_rgb))
        batch = torch.stack(tensors).to(device)  # (9, 3, 224, 224)

        with torch.no_grad():
            f_maps = backbone(batch)
            feats = F.adaptive_avg_pool2d(f_maps, (1, 1)).flatten(1).cpu()  # (9, 1024)

        records.append({
            "id_code": id_code,
            "x": feats.float(),
            "y": int(row["binary_label"]),
            "diagnosis": int(row["diagnosis"]),
        })

        if (i + 1) % 100 == 0 or (i + 1) == len(rows):
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            print(f"  [{split_name}] {i+1}/{len(rows)} cached ({rate:.1f} img/s)", flush=True)

    torch.save(records, out_path)
    print(f"Saved {len(records)} records to {out_path} in {time.time() - t0:.1f}s.")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Opening zip: {ZIP_PATH}")
    zf = zipfile.ZipFile(ZIP_PATH)
    backbone = load_backbone(device)

    for split in ["val", "test", "train"]:
        cache_split(split, zf, backbone, device)


if __name__ == "__main__":
    main()
