"""
cache_sector_crops.py
=====================
Pre-extract the 9 ETDRS sector crops (224x224) for every APTOS split
and save as a single uint8 tensor: shape (N, 9, 3, 224, 224).

This eliminates the per-epoch CPU bottleneck (FOV mask + disc detection +
fovea search + 9 crops) during fine-tuning. Training then just loads
pre-computed crops from disk (~5s per split on SSD).

Output: models/sector_crops_{train,val,test}.pt  (~4.6 GB total)
"""

import os, sys, time, csv
import cv2, numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from etdrs_grid import extract_regions

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLITS_DIR = os.path.join(ROOT, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_split(name):
    return list(csv.DictReader(open(os.path.join(SPLITS_DIR, f"aptos_{name}_split.csv"))))


def cache_split(split_name):
    rows = load_split(split_name)
    out_path = os.path.join(MODELS_DIR, f"sector_crops_{split_name}.pt")
    partial_path = os.path.join(MODELS_DIR, f"sector_crops_{split_name}.partial.pt")

    if os.path.exists(partial_path):
        raw = torch.load(partial_path, weights_only=False)
        if isinstance(raw["crops"], torch.Tensor):
            data = {
                "crops": [raw["crops"][i] for i in range(raw["crops"].shape[0])],
                "labels": raw["labels"].tolist() if isinstance(raw["labels"], torch.Tensor) else list(raw["labels"]),
                "diagnoses": raw["diagnoses"].tolist() if isinstance(raw["diagnoses"], torch.Tensor) else list(raw["diagnoses"]),
                "ids": list(raw["ids"]),
            }
        else:
            data = raw
        done = len(data["crops"])
        print(f"[{split_name}] resuming: {done}/{len(rows)}")
    else:
        data = {"crops": [], "labels": [], "diagnoses": [], "ids": []}
        done = 0

    t0 = time.time()
    for i, row in enumerate(rows):
        if i < done:
            continue
        img = cv2.imread(row["filepath"])
        crops, sectors, meta = extract_regions(img, out_size=224)
        # stack 9 crops -> (9, 3, 224, 224) uint8
        stack = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops], axis=0)
        stack = np.transpose(stack, (0, 3, 1, 2))  # (9, 3, 224, 224)
        data["crops"].append(torch.from_numpy(stack.copy()))
        data["labels"].append(int(row["binary_label"]))
        data["diagnoses"].append(int(row["diagnosis"]))
        data["ids"].append(row["id_code"])

        if (i + 1) % 200 == 0 or (i + 1) == len(rows):
            elapsed = time.time() - t0
            rate = (i + 1 - done) / max(elapsed, 1e-6)
            print(f"  [{split_name}] {i+1}/{len(rows)} done ({rate:.2f} img/s)", flush=True)
            # Save partial (concatenate tensors for efficiency)
            torch.save({
                "crops": torch.stack(data["crops"]),
                "labels": torch.tensor(data["labels"], dtype=torch.long),
                "diagnoses": torch.tensor(data["diagnoses"], dtype=torch.long),
                "ids": data["ids"],
            }, partial_path)

    # Final save
    torch.save({
        "crops": torch.stack(data["crops"]),
        "labels": torch.tensor(data["labels"], dtype=torch.long),
        "diagnoses": torch.tensor(data["diagnoses"], dtype=torch.long),
        "ids": data["ids"],
    }, out_path)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f"[{split_name}] saved {len(data['crops'])} records to {out_path}")


def main():
    for split in ["train", "val", "test"]:
        cache_split(split)


if __name__ == "__main__":
    main()
PY