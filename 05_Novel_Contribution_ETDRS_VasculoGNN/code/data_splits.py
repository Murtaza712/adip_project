"""
data_splits.py
==============
Audit dataset/aptos2019_raw/ and generate Faraz's exact stratified 70/10/20
Train / Val / Test splits (2,562 / 367 / 733 scans, random_state=42) on the
original high-resolution APTOS 2019 training cohort.

Outputs:
    models/aptos_raw_{train,val,test}_split.csv
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(CODE_DIR)
REPO_ROOT = os.path.dirname(MODULE_DIR)
RAW_ROOT = os.path.join(REPO_ROOT, "dataset", "aptos2019_raw")
MODELS_DIR = os.path.join(MODULE_DIR, "models")


def resolve_raw_paths():
    """Locate train.csv and the high-resolution train_images directory."""
    csv_path = os.path.join(RAW_ROOT, "train.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing APTOS train.csv at {csv_path}")

    for cand in [
        os.path.join(RAW_ROOT, "aptos2019-blindness-detection", "train_images"),
        os.path.join(RAW_ROOT, "train_images"),
    ]:
        if os.path.isdir(cand):
            return csv_path, cand

    raise FileNotFoundError(f"Could not find train_images directory inside {RAW_ROOT}")


def build_and_save_splits(seed: int = 42):
    """Create stratified 70/10/20 splits matching 02_Paper_Replication_Zedadra2025."""
    csv_path, img_dir = resolve_raw_paths()
    df = pd.read_csv(csv_path)
    df["filepath"] = df["id_code"].apply(lambda x: os.path.join(img_dir, f"{x}.png"))
    df["exists"] = df["filepath"].apply(os.path.exists)
    df = df[df["exists"]].drop(columns=["exists"]).reset_index(drop=True)

    # Binary target: Stage 0 (Normal) vs Stages 1-4 (Referable/Any DR)
    df["binary_label"] = (df["diagnosis"] > 0).astype(int)

    # Exact same stratified split logic as Zedadra replication Notebook 1
    train_val_df, test_df = train_test_split(
        df, test_size=0.20, random_state=seed, stratify=df["diagnosis"]
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.125, random_state=seed, stratify=train_val_df["diagnosis"]
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, split_df in splits.items():
        out_path = os.path.join(MODELS_DIR, f"aptos_raw_{name}_split.csv")
        split_df.reset_index(drop=True).to_csv(out_path, index=False)

    return splits


if __name__ == "__main__":
    splits = build_and_save_splits()
    for name, sdf in splits.items():
        pos = int(sdf["binary_label"].sum())
        print(f"[{name:5s}] {len(sdf):4d} scans | Normal={len(sdf)-pos} | DR+={pos}")
