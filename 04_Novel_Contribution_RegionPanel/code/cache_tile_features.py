"""
cache_tile_features.py
======================
Tests the hypothesis that tiny lesions (microaneurysms, sparse exudates) are
lost when each ETDRS sector is squeezed to 224x224.

For every APTOS scan (raw native resolution, read straight from the zip):
  1. Crop to the fundus FOV bounding box and make it square.
  2. Resize to 1344x1344 (FOV diameter ~ 1344 px, i.e. roughly 0.55x native).
  3. Cut into a 6x6 grid of 224x224 tiles (no further downsampling).
  4. Keep tiles that are >=50% inside the circular FOV (mask).
  5. Embed each tile with the frozen ImageNet DenseNet-121 (GAP, 1024-D).

Output: models/tile_features_{split}.pt
        {"feats": (N,36,1024) fp16, "mask": (N,36) bool, "ids": [...], "y": (N,), "stage": (N,)}
"""

import os, csv, time, zipfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
SPLITS_DIR = os.path.join(ROOT, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
ZIP_PATH = os.path.expanduser("~/Downloads/aptos2019-blindness-detection.zip")

GRID = 6
TILE = 224
SIDE = GRID * TILE  # 1344
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def fov_square_crop(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 15)
    if len(xs) < 1000:
        h, w = img.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        return img[y0:y0 + s, x0:x0 + s]
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = max(x1 - x0, y1 - y0) // 2
    h, w = img.shape[:2]
    canvas = np.zeros((2 * half, 2 * half, 3), dtype=img.dtype)
    sy0, sy1 = max(cy - half, 0), min(cy + half, h)
    sx0, sx1 = max(cx - half, 0), min(cx + half, w)
    canvas[sy0 - (cy - half):sy1 - (cy - half), sx0 - (cx - half):sx1 - (cx - half)] = img[sy0:sy1, sx0:sx1]
    return canvas


_yy, _xx = np.mgrid[0:SIDE, 0:SIDE]
_circle = ((_xx - SIDE / 2) ** 2 + (_yy - SIDE / 2) ** 2) <= (SIDE / 2) ** 2


class TileDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.zf = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.zf is None:
            self.zf = zipfile.ZipFile(ZIP_PATH)
        r = self.rows[i]
        raw = self.zf.read(f"train_images/{r['id_code']}.png")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        img = fov_square_crop(img)
        img = cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        t = torch.from_numpy(rgb).permute(2, 0, 1)                      # (3,1344,1344)
        t = t.unfold(1, TILE, TILE).unfold(2, TILE, TILE)               # (3,6,6,224,224)
        t = t.permute(1, 2, 0, 3, 4).reshape(GRID * GRID, 3, TILE, TILE)
        m = _circle.reshape(GRID, TILE, GRID, TILE).mean(axis=(1, 3)).reshape(-1) >= 0.5
        return t.half(), torch.from_numpy(m), i


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.densenet121(weights="IMAGENET1K_V1").features.eval().to(device)
    for p in net.parameters():
        p.requires_grad = False

    for split in ["val", "test", "train"]:
        out = os.path.join(MODELS_DIR, f"tile_features_{split}.pt")
        if os.path.exists(out):
            print(f"[{split}] exists, skipping")
            continue
        rows = list(csv.DictReader(open(os.path.join(SPLITS_DIR, f"aptos_{split}_split.csv"))))
        loader = DataLoader(TileDataset(rows), batch_size=4, num_workers=4, shuffle=False)
        feats = torch.zeros(len(rows), GRID * GRID, 1024, dtype=torch.float16)
        mask = torch.zeros(len(rows), GRID * GRID, dtype=torch.bool)
        t0 = time.time()
        done = 0
        with torch.no_grad():
            for tiles, m, idx in loader:
                B = tiles.shape[0]
                x = tiles.view(B * GRID * GRID, 3, TILE, TILE).to(device)
                with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    f = F.adaptive_avg_pool2d(net(x), 1).flatten(1)
                feats[idx] = f.view(B, GRID * GRID, 1024).half().cpu()
                mask[idx] = m
                done += B
                if done % 200 < 4 or done == len(rows):
                    print(f"  [{split}] {done}/{len(rows)} ({done / (time.time() - t0):.1f} img/s)", flush=True)
        torch.save({
            "feats": feats, "mask": mask,
            "ids": [r["id_code"] for r in rows],
            "y": torch.tensor([int(r["binary_label"]) for r in rows]),
            "stage": torch.tensor([int(r["diagnosis"]) for r in rows]),
        }, out)
        print(f"[{split}] saved {out} in {time.time() - t0:.0f}s (mean valid tiles/img = {mask.float().sum(1).mean():.1f})")


if __name__ == "__main__":
    main()
