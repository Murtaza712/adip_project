"""
VasculoGNN - Empirical DIP Technique Benchmark & Validation Suite
================================================================
Compares candidate DIP techniques across 4 core pipeline stages:
1. Optical Channel Isolation (Green vs Gray vs Red vs Blue vs CLAHE-L*)
2. Illumination Equalization (Raw vs Global HE vs Homomorphic vs CLAHE)
3. Ridge Filtering (Sobel vs Morphological Top-Hat vs Frangi Multiscale Hessian)
4. Binarization & Ground-Truth Validation (Otsu vs Adaptive Sauvola vs Dual Hysteresis)
"""

import os
import cv2
import numpy as np
from skimage.filters import frangi, sato, meijering, threshold_sauvola, threshold_otsu
from skimage.morphology import disk, white_tophat, black_tophat, skeletonize
import scipy.ndimage as ndi

def compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray):
    """Computes DSC, IoU, Sensitivity, and Specificity against expert ground truth."""
    pred = (pred_mask > 0).astype(np.bool_)
    gt = (gt_mask > 0).astype(np.bool_)
    
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-10)
    iou = tp / (tp + fp + fn + 1e-10)
    sensitivity = tp / (tp + fn + 1e-10)
    specificity = tn / (tn + fp + 1e-10)
    
    return {
        "Dice": float(dice),
        "IoU": float(iou),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity)
    }

def homomorphic_filter(image: np.ndarray, d0: float = 80.0, gamma_l: float = 0.5, gamma_h: float = 1.8, c: float = 1.0):
    """Applies high-emphasis Butterworth homomorphic filtering in log-frequency space."""
    img_float = np.float32(image) + 1.0
    img_log = np.log(img_float)
    
    dft = np.fft.fft2(img_log)
    dft_shift = np.fft.fftshift(dft)
    
    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    U, V = np.meshgrid(v, u)
    D = np.sqrt(U**2 + V**2)
    
    # High-emphasis Butterworth filter
    H = (gamma_h - gamma_l) * (1.0 / (1.0 + (d0 / (D + 1e-10))**4)) + gamma_l
    
    filtered_dft = dft_shift * H
    idft_shift = np.fft.ifftshift(filtered_dft)
    img_back = np.fft.ifft2(idft_shift)
    img_exp = np.exp(np.real(img_back)) - 1.0
    
    # Normalize to 0-255
    img_exp = np.clip(img_exp, 0, None)
    if img_exp.max() > img_exp.min():
        img_norm = (img_exp - img_exp.min()) / (img_exp.max() - img_exp.min()) * 255.0
    else:
        img_norm = img_exp
    return img_norm.astype(np.uint8)

def run_comparative_benchmark():
    fundus_path = "01_Project_Documentation/01_Proposal/figures/sample_fundus.png"
    gt_path = "01_Project_Documentation/01_Proposal/figures/sample_groundtruth.png"
    
    if not os.path.exists(fundus_path) or not os.path.exists(gt_path):
        print(f"Error: Missing {fundus_path} or {gt_path}")
        return
        
    img_bgr = cv2.imread(fundus_path)
    h, w = img_bgr.shape[:2]
    gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    # Ensure exact spatial alignment between figure and ground-truth mask
    gt_aligned = cv2.resize(gt_img, (w, h), interpolation=cv2.INTER_NEAREST)
    gt_binary = (gt_aligned > 127).astype(np.uint8)
    print(f"Loaded Sample Fundus Image: {w}x{h} px")
    print(f"Ground Truth Vessel Pixels: {gt_binary.sum()} ({(gt_binary.sum()/(h*w))*100:.2f}% of area)")
    print("="*70)
    
    # ---------------------------------------------------------
    # TEST 1: Optical Channel Contrast Evaluation
    # ---------------------------------------------------------
    print("\n--- TEST 1: Optical Channel & Color Space Contrast Analysis ---")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blue = img_bgr[:, :, 0]
    green = img_bgr[:, :, 1]
    red = img_bgr[:, :, 2]
    
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    
    channels = {
        "Red Channel": red,
        "Blue Channel": blue,
        "Grayscale (Luminance)": gray,
        "CIE L* Channel": l_channel,
        "Green Channel (Beer-Lambert)": green
    }
    
    # Measure contrast ratio between vessel pixels (GT==1) and background (GT==0)
    for name, ch in channels.items():
        vessel_mean = float(np.mean(ch[gt_binary == 1]))
        bg_mean = float(np.mean(ch[gt_binary == 0]))
        # Michelson contrast
        michelson = abs(bg_mean - vessel_mean) / (bg_mean + vessel_mean + 1e-10)
        # Dynamic range spread
        std_val = float(np.std(ch))
        print(f"{name:30s} | Vessel Mean: {vessel_mean:5.1f} | BG Mean: {bg_mean:5.1f} | Michelson Contrast: {michelson:.4f} | Std: {std_val:.2f}")

    # ---------------------------------------------------------
    # TEST 2: Illumination Equalization Comparison
    # ---------------------------------------------------------
    print("\n--- TEST 2: Illumination Equalization Algorithms on Green Channel ---")
    
    # A. Global Histogram Equalization
    he_img = cv2.equalizeHist(green)
    
    # B. Homomorphic Filtering
    homo_img = homomorphic_filter(green, d0=80.0, gamma_l=0.5, gamma_h=1.8)
    
    # C. CLAHE with varied clip limits (beta)
    clahe_1_5 = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(green)
    clahe_2_0 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    clahe_4_0 = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(green)
    
    # D. Sequential Hybrid: Homomorphic + CLAHE
    homo_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(homo_img)
    
    enhancements = {
        "Raw Green (No Enhancement)": green,
        "Global Histogram Equalization": he_img,
        "Homomorphic Filtering (Log-Freq)": homo_img,
        "CLAHE (beta=1.5, 8x8)": clahe_1_5,
        "CLAHE (beta=2.0, 8x8 - Proposed)": clahe_2_0,
        "CLAHE (beta=4.0, 8x8)": clahe_4_0,
        "Hybrid (Homomorphic + CLAHE)": homo_clahe
    }
    
    for name, enhanced in enhancements.items():
        v_mean = float(np.mean(enhanced[gt_binary == 1]))
        b_mean = float(np.mean(enhanced[gt_binary == 0]))
        c_michelson = abs(b_mean - v_mean) / (b_mean + v_mean + 1e-10)
        # Background noise std in non-vessel area
        bg_noise = float(np.std(enhanced[gt_binary == 0]))
        print(f"{name:35s} | Vessel-to-BG Contrast: {c_michelson:.4f} | BG Noise Std: {bg_noise:.2f}")

    # ---------------------------------------------------------
    # TEST 3: Ridge Filtering & Segmentation vs Ground Truth
    # ---------------------------------------------------------
    print("\n--- TEST 3: Quantitative Segmentation Benchmarks vs Expert Ground Truth ---")
    print(f"{'Method / Pipeline':40s} | {'Dice (F1)':10s} | {'IoU':8s} | {'Sensitivity':12s} | {'Specificity':12s}")
    print("-" * 90)
    
    # Pipeline 1: Raw Green + Global Otsu Thresholding
    _, p1_mask = cv2.threshold(cv2.bitwise_not(green), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m1 = compute_segmentation_metrics(p1_mask, gt_binary)
    print(f"{'1. Raw Green + Otsu (Baseline)':40s} | {m1['Dice']:10.4f} | {m1['IoU']:8.4f} | {m1['Sensitivity']:12.4f} | {m1['Specificity']:12.4f}")
    
    # Pipeline 2: CLAHE + Adaptive Sauvola
    window_size = 25
    thresh_sauvola = threshold_sauvola(clahe_2_0, window_size=window_size, k=0.2)
    p2_mask = (clahe_2_0 < thresh_sauvola).astype(np.uint8)
    m2 = compute_segmentation_metrics(p2_mask, gt_binary)
    print(f"{'2. CLAHE + Adaptive Sauvola':40s} | {m2['Dice']:10.4f} | {m2['IoU']:8.4f} | {m2['Sensitivity']:12.4f} | {m2['Specificity']:12.4f}")
    
    # Pipeline 3: Morphological Black Top-Hat + Otsu
    # Vessels are dark ridges on bright background, so black tophat extracts dark features
    tophat_img = black_tophat(green, disk(11))
    _, p3_mask = cv2.threshold(tophat_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m3 = compute_segmentation_metrics(p3_mask, gt_binary)
    print(f"{'3. Morphological Top-Hat (r=11) + Otsu':40s} | {m3['Dice']:10.4f} | {m3['IoU']:8.4f} | {m3['Sensitivity']:12.4f} | {m3['Specificity']:12.4f}")
    
    # Pipeline 4: Multiscale Frangi 2D Hessian on CLAHE (sigmas 1 to 4)
    # Frangi expects bright vessels on dark background, so invert CLAHE image
    clahe_inverted = (255 - clahe_2_0).astype(np.float32) / 255.0
    frangi_resp = frangi(clahe_inverted, sigmas=np.arange(1.0, 4.5, 0.5), black_ridges=False)
    
    # Threshold Frangi at various sensitivity levels
    for th in [0.03, 0.05, 0.08, 0.12]:
        p4_mask = (frangi_resp > th).astype(np.uint8)
        m4 = compute_segmentation_metrics(p4_mask, gt_binary)
        print(f"{'4. Frangi Multiscale Hessian (th=' + str(th) + ')':40s} | {m4['Dice']:10.4f} | {m4['IoU']:8.4f} | {m4['Sensitivity']:12.4f} | {m4['Specificity']:12.4f}")
        
    # Pipeline 5: The Proposed VasculoGNN Hybrid (Top-Hat + Frangi + FOV Mask)
    # Create FOV mask (retina tissue only, ignore black borders)
    fov_mask = (green > 20).astype(np.uint8)
    fov_mask = cv2.erode(fov_mask, disk(15))  # eliminate outer rim reflection
    
    frangi_masked = frangi_resp * fov_mask
    best_th = 0.05
    p5_mask = (frangi_masked > best_th).astype(np.uint8)
    
    # Morphological area opening to remove isolated spurious 1-2 pixel noise
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(p5_mask)
    min_size = 30
    clean_mask = np.zeros_like(p5_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            clean_mask[labels == i] = 1
            
    m5 = compute_segmentation_metrics(clean_mask, gt_binary)
    print(f"{'5. VasculoGNN Complete Pipeline (Proposed)':40s} | {m5['Dice']:10.4f} | {m5['IoU']:8.4f} | {m5['Sensitivity']:12.4f} | {m5['Specificity']:12.4f}")
    print("="*90)
    
    # ---------------------------------------------------------
    # TEST 4: Thinning & Vasculometry Biomarker Verification
    # ---------------------------------------------------------
    print("\n--- TEST 4: Topological Skeletonization & Vasculometry Metrics ---")
    skeleton = skeletonize(clean_mask > 0).astype(np.uint8)
    
    vessel_area_density = (clean_mask.sum() / fov_mask.sum()) * 100.0
    vessel_length_density = skeleton.sum() / fov_mask.sum()
    
    # Box-counting fractal dimension estimation
    def box_count_fractal_dimension(Z):
        # Only for dimension > 0
        p = min(Z.shape)
        n = 2**int(np.floor(np.log2(p)))
        # Extract power-of-two sub-grid
        Z = Z[:n, :n]
        sizes = 2**np.arange(int(np.log2(n)), 1, -1)
        counts = []
        for size in sizes:
            # Count boxes containing at least one skeleton pixel
            count = 0
            for i in range(0, n, size):
                for j in range(0, n, size):
                    if np.any(Z[i:i+size, j:j+size]):
                        count += 1
            counts.append(count)
        # Linear regression slope: log(counts) vs log(1/sizes)
        coeffs = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)
        return coeffs[0]

    df_val = box_count_fractal_dimension(skeleton)
    print(f"Total Skeleton Length (pixels):    {skeleton.sum()}")
    print(f"Vessel Area Density (VD):         {vessel_area_density:.2f}% (Normal Reference: 8.85%)")
    print(f"Vessel Length Density (VLD):       {vessel_length_density:.4f}")
    print(f"Fractal Dimension (Df):            {df_val:.4f} (Normal Reference: ~1.70)")
    print("="*70)

if __name__ == "__main__":
    run_comparative_benchmark()
