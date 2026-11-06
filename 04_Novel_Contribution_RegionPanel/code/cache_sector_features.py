"""
cache_sector_features.py
For each APTOS split (train/val/test):
  1. Load image -> FOV-inscribed ETDRS 9-sector crops (224x224, masked).
  2. Run frozen DenseNet121 (ImageNet weights, GAP) on the 9 crops.
  3. Save a list of dicts:
       x          : torch.Tensor shape (9, 1024)  -- per-sector embedding
       y          : int (binary_label: 0 Normal / 1 DR)
       diagnosis  : int (0-4 APTOS severity)
       id_code    : str
       filepath   : str
       fovea      : (x, y) in original pixels
       fov        : (cx, cy, r)
  4. Save to models/sector_features_{split}.pt

Resumable: progress saved every 50 images; rerunning continues from the last
completed image if a partial file exists.
"""

import os, sys, time, csv, random, argparse
import cv2, numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from etdrs_grid import extract_regions

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ROOT = /home/faraz/Projects/adip
SPLITS_DIR = os.path.join(ROOT, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def load_backbone(device):
    m = models.densenet121(weights="IMAGENET1K_V1")
    m.eval()
    backbone = m.features
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone.to(device)


@torch.no_grad()
def embed_crops(backbone, crops, device):
    """crops: list of (H,W,3) uint8 arrays -> (9, 1024) tensor."""
    # Convert each crop via PIL + transform to match the replication's preprocessing
    batch = []
    for c in crops:
        pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        batch.append(eval_transform(pil))
    x = torch.stack(batch, dim=0).to(device)           # (9, 3, 224, 224)
    f = backbone(x)                                    # (9, 1024, 7, 7)
    f = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)    # (9, 1024)
    return f.detach().cpu()


def load_split_csv(name):
    path = os.path.join(SPLITS_DIR, f"aptos_{name}_split.csv")
    rows = list(csv.DictReader(open(path)))
    return rows


def cache_split(split_name, backbone, device):
    rows = load_split_csv(split_name)
    out_path = os.path.join(MODELS_DIR, f"sector_features_{split_name}.pt")
    partial_path = os.path.join(MODELS_DIR, f"sector_features_{split_name}.partial.pt")

    # Resume from partial if present
    if os.path.exists(partial_path):
        data = torch.load(partial_path, weights_only=False)
        done_ids = {d["id_code"] for d in data}
        pass
    else:
        data = []
        done_ids = set()

    t0 = time.time()
    n_done = 0
    n_failed = 0
    for i, row in enumerate(rows):
        ic = row["id_code"]
        if ic in done_ids:
            continue
        try:
            img = cv2.imread(row["filepath"])
            if img is None:
                raise RuntimeError("unreadable")
            crops, sectors, meta = extract_regions(img, out_size=224)
            feats = embed_crops(backbone, crops, device)   # (9, 1024)
            data.append({
                "id_code": ic,
                "x": feats,
                "y": int(row["binary_label"]),
                "diagnosis": int(row["diagnosis"]),
                "filepath": row["filepath"],
                "fovea": meta["fovea"],
            })
            done_ids.add(ic)
            n_done += 1
        except Exception as e:
            n_failed += 1
            if n_failed <= 10:
                pass
            continue

        if n_done % 50 == 0:
            torch.save(data, partial_path)
            elapsed = time.time() - t0
            rate = n_done / max(elapsed, 1e-6)
            pass

    torch.save(data, out_path)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--limit", type=int, default=0, help="Process only first N rows (0 = all)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pass
    backbone = load_backbone(device)
    pass
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        if args.limit:
            rows = load_split_csv(split)
            rows = rows[:args.limit]
            # temporarily monkeypatch load_split_csv result by writing a trimmed csv? Simpler: cache one split manually
            _cache_rows(split, rows, backbone, device, limit=True)
        else:
            cache_split(split, backbone, device)
    pass


def _cache_rows(split_name, rows, backbone, device, limit=False):
    # Same as cache_split but using a pre-trimmed row list; saves to a temp file
    suffix = "_demo" if limit else ""
    out_path = os.path.join(MODELS_DIR, f"sector_features_{split_name}{suffix}.pt")
    partial_path = os.path.join(MODELS_DIR, f"sector_features_{split_name}{suffix}.partial.pt")
    if os.path.exists(partial_path):
        data = torch.load(partial_path, weights_only=False)
        done_ids = {d["id_code"] for d in data}
    else:
        data = []; done_ids = set()
    t0 = time.time(); n_done = 0; n_failed = 0
    for row in rows:
        ic = row["id_code"]
        if ic in done_ids: continue
        try:
            img = cv2.imread(row["filepath"])
            if img is None: raise RuntimeError("unreadable")
            crops, sectors, meta = extract_regions(img, out_size=224)
            feats = embed_crops(backbone, crops, device)
            data.append({"id_code": ic, "x": feats, "y": int(row["binary_label"]),
                        "diagnosis": int(row["diagnosis"]), "filepath": row["filepath"],
                        "fovea": meta["fovea"]})
            done_ids.add(ic); n_done += 1
        except Exception as e:
            n_failed += 1
            pass
            continue
        if n_done % 50 == 0:
            torch.save(data, partial_path)
            elapsed = time.time() - t0
            pass
    torch.save(data, out_path)
    if os.path.exists(partial_path): os.remove(partial_path)
    pass


if __name__ == "__main__":
    main()