"""
extract_dinov3_features.py
==========================
Extract DINOv3 ViT-S/16 CLS-token embeddings (384-D) for the 9 ETDRS sectors
of every APTOS split. Runs with the veundigocv venv (Python 3.14, has
transformers + safetensors).

Usage (run with veundigocv python):
    /home/faraz/Projects/veundigocv/.venv/bin/python extract_dinov3_features.py

Output: 04_Novel_Contribution_RegionPanel/models/sector_features_dinov3_{split}.pt
        each record: {"x": (9, 384) float32, "y": int, "diagnosis": int, "id_code": str}
"""

import os, sys, time, csv
import cv2, numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoImageProcessor

# Import the ETDRS extractor from the adip code folder
ADIP_ROOT = "/home/faraz/Projects/adip"
sys.path.insert(0, os.path.join(ADIP_ROOT, "04_Novel_Contribution_RegionPanel", "code"))
from etdrs_grid import extract_regions

MODEL_PATH = "/home/faraz/Projects/veundigocv/data/models/dinov3_pretrained"
SPLITS_DIR = os.path.join(ADIP_ROOT, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
OUT_DIR = os.path.join(ADIP_ROOT, "04_Novel_Contribution_RegionPanel", "models")
os.makedirs(OUT_DIR, exist_ok=True)


def load_split(name):
    return list(csv.DictReader(open(os.path.join(SPLITS_DIR, f"aptos_{name}_split.csv"))))


def extract_one_image(img_bgr, model, processor, device):
    """Return (9, 384) tensor of CLS embeddings for the 9 sectors."""
    crops, sectors, meta = extract_regions(img_bgr, out_size=224)
    # Convert crops to PIL RGB
    pil_crops = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
    # Batch all 9 through DINOv3
    inputs = processor(images=pil_crops, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    # CLS token = first token of last_hidden_state
    cls = out.last_hidden_state[:, 0, :]   # (9, 384)
    return cls.detach().cpu().float()


def cache_split(split_name, model, processor, device):
    rows = load_split(split_name)
    out_path = os.path.join(OUT_DIR, f"sector_features_dinov3_{split_name}.pt")
    partial_path = os.path.join(OUT_DIR, f"sector_features_dinov3_{split_name}.partial.pt")

    if os.path.exists(partial_path):
        raw = torch.load(partial_path, weights_only=False)
        data = {
            "x": [raw["x"][i] for i in range(raw["x"].shape[0])],
            "y": raw["y"].tolist() if isinstance(raw["y"], torch.Tensor) else list(raw["y"]),
            "diagnosis": raw["diagnosis"].tolist() if isinstance(raw["diagnosis"], torch.Tensor) else list(raw["diagnosis"]),
            "ids": list(raw["ids"]),
        }
        done = len(data["x"])
        print(f"[{split_name}] resuming: {done}/{len(rows)}")
    else:
        data = {"x": [], "y": [], "diagnosis": [], "ids": []}
        done = 0

    t0 = time.time()
    for i, row in enumerate(rows):
        if i < done:
            continue
        img = cv2.imread(row["filepath"])
        if img is None:
            print(f"  FAILED read {row['id_code']}")
            continue
        try:
            feats = extract_one_image(img, model, processor, device)  # (9, 384)
            data["x"].append(feats)
            data["y"].append(int(row["binary_label"]))
            data["diagnosis"].append(int(row["diagnosis"]))
            data["ids"].append(row["id_code"])
        except Exception as e:
            print(f"  FAILED {row['id_code']}: {e}")
            continue

        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            elapsed = time.time() - t0
            rate = (i + 1 - done) / max(elapsed, 1e-6)
            print(f"  [{split_name}] {i+1}/{len(rows)} done ({rate:.2f} img/s)", flush=True)
            torch.save({
                "x": torch.stack(data["x"]),
                "y": torch.tensor(data["y"], dtype=torch.long),
                "diagnosis": torch.tensor(data["diagnosis"], dtype=torch.long),
                "ids": data["ids"],
            }, partial_path)

    torch.save({
        "x": torch.stack(data["x"]),
        "y": torch.tensor(data["y"], dtype=torch.long),
        "diagnosis": torch.tensor(data["diagnosis"], dtype=torch.long),
        "ids": data["ids"],
    }, out_path)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f"[{split_name}] saved {len(data['x'])} records to {out_path}")


def main():
    print("Loading DINOv3 ViT-S/16...")
    model = AutoModel.from_pretrained(MODEL_PATH)
    processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on {device}. hidden_size={model.config.hidden_size}")

    for split in ["train", "val", "test"]:
        cache_split(split, model, processor, device)
    print("All splits cached.")


if __name__ == "__main__":
    main()
PY