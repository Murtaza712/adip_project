"""
VasculoGNN - Empirical Testing on Real ODIR-5K Patient Scans
===========================================================
Runs empirical DIP tests across real clinical images from train_dr_5stage.csv:
1. Compares Stage 0 (Normal), Stage 2 (Moderate DR), Stage 4 (Proliferative DR)
2. Tests Optical Preprocessing (Green Channel + CLAHE beta=2.0)
3. Tests Multiscale Frangi 2D Hessian Vesselness Filter
4. Measures whether clinical biomarkers (VD, VLD, Fractal Dimension Df)
   actually differentiate healthy retinas from severe diabetic retinopathy!
"""

import os
import cv2
import numpy as np
import pandas as pd
from skimage.filters import frangi
from skimage.morphology import disk, skeletonize

def compute_retina_fov(gray_img: np.ndarray):
    """Computes binary mask of retinal tissue, suppressing camera black border."""
    mask = (gray_img > 18).astype(np.uint8)
    # Morphological erosion to strip bright camera ring edge
    mask = cv2.erode(mask, disk(10))
    return mask

def box_count_fractal_dimension(Z: np.ndarray) -> float:
    """Computes box-counting fractal dimension of a binary skeleton."""
    p = min(Z.shape)
    if p < 16:
        return 0.0
    n = 2**int(np.floor(np.log2(p)))
    Z_sub = Z[:n, :n]
    sizes = 2**np.arange(int(np.log2(n)), 1, -1)
    counts = []
    for size in sizes:
        count = 0
        for i in range(0, n, size):
            for j in range(0, n, size):
                if np.any(Z_sub[i:i+size, j:j+size]):
                    count += 1
        counts.append(count)
    if len(sizes) < 2 or any(c == 0 for c in counts):
        return 0.0
    coeffs = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)
    return float(coeffs[0])

def analyze_scan(filepath: str, stage: int):
    """Runs end-to-end DIP pipeline on a real clinical fundus scan."""
    if not os.path.exists(filepath):
        print(f"Skipping missing: {filepath}")
        return None
        
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        return None
        
    h, w = img_bgr.shape[:2]
    # Resize to standard working resolution (1024x768) for fast deterministic DIP
    scale = 1024.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    green = img_resized[:, :, 1]
    
    # 1. FOV Mask
    fov = compute_retina_fov(gray)
    fov_area = int(fov.sum())
    if fov_area < 5000:
        return None
        
    # 2. Phase 1: Optical Restoration (CLAHE beta=2.0 on Green Channel)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    green_clahe = clahe.apply(green)
    
    # 3. Phase 2: Multiscale Frangi Hessian Ridge Filter
    # Invert so vessels are bright ridges
    inv_clahe = (255 - green_clahe).astype(np.float32) / 255.0
    # Evaluate across Gaussian scales sigma in [1.0, 3.5]
    vesselness = frangi(inv_clahe, sigmas=np.arange(1.0, 3.6, 0.8), black_ridges=False)
    
    # Mask by FOV
    vesselness_masked = vesselness * fov
    
    # Threshold at 0.04
    binary_vessels = (vesselness_masked > 0.04).astype(np.uint8)
    
    # Area opening: eliminate isolated 1-5 pixel noise specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_vessels)
    clean_vessels = np.zeros_like(binary_vessels)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 15:
            clean_vessels[labels == i] = 1
            
    # 4. Phase 3: Topological Thinning
    skeleton = skeletonize(clean_vessels > 0).astype(np.uint8)
    
    # 5. Extract Standard Clinical Biomarkers
    vd = (clean_vessels.sum() / fov_area) * 100.0
    vld = skeleton.sum() / fov_area
    df = box_count_fractal_dimension(skeleton)
    
    return {
        "filename": os.path.basename(filepath),
        "stage": stage,
        "width": w,
        "height": h,
        "fov_pixels": fov_area,
        "vessel_pixels": int(clean_vessels.sum()),
        "skeleton_pixels": int(skeleton.sum()),
        "VD (%)": round(vd, 2),
        "VLD": round(vld, 4),
        "Df": round(df, 4)
    }

def main():
    csv_path = "dataset/train_dr_5stage.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} records from {csv_path}")
    
    results = []
    for stage_id in [0, 1, 2, 3, 4]:
        stage_df = df[df["stage"] == stage_id]
        samples = stage_df.head(4)
        for _, row in samples.iterrows():
            fname = row["filename"]
            # Resolve path relative to local repo
            local_path = os.path.join("dataset/ODIR-5K/ODIR-5K/Training Images", fname)
            if not os.path.exists(local_path):
                local_path = row["filepath"]
            res = analyze_scan(local_path, stage_id)
            if res is not None:
                results.append(res)
                print(f"{res['filename']:16s} | {res['stage']:5d} | {res['width']}x{res['height']:<6d} | {res['VD (%)']:7.2f}% | {res['VLD']:8.4f} | {res['Df']:8.4f}")
                
    # Aggregate statistics per stage
    res_df = pd.DataFrame(results)
    print("\n" + "="*65)
    print("EMPERICAL BIOMARKER DISCRIMINATION SUMMARY BY STAGE")
    print("="*65)
    summary = res_df.groupby("stage")[["VD (%)", "VLD", "Df"]].agg(["mean", "std"])
    print(summary)

if __name__ == "__main__":
    main()
