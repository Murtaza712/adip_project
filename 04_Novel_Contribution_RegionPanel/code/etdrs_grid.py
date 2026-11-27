"""
FOV-Inscribed 9-Sector Fundus Region Extractor
Deterministic layout for APTOS-style fundus frames:

  1. Field of view: binary fundus circle from a global intensity threshold.
  2. Fovea (macula): the large dark, vessel-poor spot, searched inside the
     central 60% of the FOV — where the macula almost always lies.
  3. Grid: ETDRS-style proportions inscribed in the FOV circle
     (central circle 0.22*FOV_r, inner annulus to 0.55*FOV_r, outer annulus
     to 0.95*FOV_r), quartered through the fovea. Sectors clipped to the FOV.

Sector order:
    0 central circle,  1-4 inner ring (N,E,S,W),  5-8 outer ring (N,E,S,W)
"""

import os
import math
import cv2
import numpy as np
import scipy.ndimage as ndi

_LOCATOR_CACHE = {}
_DEFAULT_LOCATOR_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "models", "fovea_disc_locator.pt"
)

SECTOR_NAMES = [
    "central",
    "inner_N", "inner_E", "inner_S", "inner_W",
    "outer_N", "outer_E", "outer_S", "outer_W",
]


def fov_mask(gray: np.ndarray, erode: int = 5):
    fov = (gray > 15).astype(np.uint8)
    if erode > 1:
        fov = cv2.erode(fov, np.ones((erode, erode), np.uint8))
    ys, xs = np.where(fov > 0)
    if len(xs) == 0:
        return fov, (gray.shape[1] / 2, gray.shape[0] / 2, min(gray.shape[:2]) / 2)
    cx, cy = float(xs.mean()), float(ys.mean())
    r = float(max(xs.max() - xs.min(), ys.max() - ys.min())) / 2.0
    return fov, (cx, cy, r)


def green_channel(img_bgr: np.ndarray) -> np.ndarray:
    return img_bgr[:, :, 1]


def find_disc(green: np.ndarray, fov: np.ndarray):
    """Return (disc_x, disc_y, disc_diameter_px, detected: bool).

    Inscribed-circle test: the optic disc is the largest round area in the
    bright mask. A local-brightness ring test rejects bright background maxima.
    """
    h, w = green.shape
    ys, xs = np.where(fov > 0)
    if len(xs) < 500:
        return None, None, None, False
    fov_r = float(max(xs.max() - xs.min(), ys.max() - ys.min())) / 2.0

    gblur = cv2.GaussianBlur(green, (5, 5), 0)
    thr = np.percentile(gblur[fov > 0], 96.0)
    bright = ((gblur >= thr).astype(np.uint8)) * fov
    dist = ndi.distance_transform_edt(bright)
    peak = float(dist.max())
    if peak < 0.045 * fov_r:            # no compact bright structure large enough to be a disc
        return None, None, None, False

    ys_p, xs_p = np.where(dist >= peak * 0.98)
    cx, cy = float(xs_p.mean()), float(ys_p.mean())
    r = peak

    # local-brightness ring test: the disc is brighter than its immediate halo
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inner = (d <= r) & (fov > 0)
    ring = (d > r) & (d <= r * 1.6) & (fov > 0)
    if inner.sum() < 20 or ring.sum() < 20:
        return None, None, None, False
    m_in = float(gblur[inner].mean())
    m_ring = float(gblur[ring].mean())
    if m_in < m_ring + 4.0:             # not locally brighter -> background maximum, not disc
        return None, None, None, False

    disc_d = 2 * r * 1.35               # inscribed circle underestimates disc diameter
    disc_d = float(np.clip(disc_d, 12.0, 0.45 * fov_r))
    return cx, cy, disc_d, True


def find_fovea(green: np.ndarray, fov: np.ndarray, f_cx: float, f_cy: float, f_r: float):
    """Return (fovea_x, fovea_y) — centroid of the large dark, vessel-poor
    macular blotch, searched inside the central 60% of the FOV."""
    h, w = green.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - f_cx) ** 2 + (yy - f_cy) ** 2)
    search = (d < 0.60 * f_r) & (fov > 0)
    if not search.any():
        return float(f_cx), float(f_cy)
    gblur = cv2.GaussianBlur(green, (25, 25), 0)
    thr = np.percentile(gblur[search], 28)
    dark = ((gblur < thr) & search).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, _, stats, cents = cv2.connectedComponentsWithStats(dark)
    best_score, best = 0.0, (float(f_cx), float(f_cy))
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < 40:
            continue
        cx, cy = cents[i]
        dist = math.hypot(cx - f_cx, cy - f_cy)
        # prefer large blobs near the FOV center (the macula almost always is)
        score = area / (1.0 + dist / max(f_r, 1.0))
        if score > best_score:
            best_score, best = score, (float(cx), float(cy))
    return best


def _sector_geometry(shape, center_xy, r1, r2, r3, fov=None):
    h, w = shape[:2]
    fx, fy = center_xy
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2(yy - fy, xx - fx)   # 0=E, pi/2=S
    dist = np.sqrt((xx - fx) ** 2 + (yy - fy) ** 2)
    quad = {
        "N": (ang <= -np.pi / 4) & (ang > -3 * np.pi / 4),
        "E": np.abs(ang) < np.pi / 4,
        "S": (ang >= np.pi / 4) & (ang < 3 * np.pi / 4),
        "W": np.abs(ang) >= 3 * np.pi / 4,
    }
    base = fov > 0 if fov is not None else np.ones((h, w), dtype=bool)
    sectors = [(dist <= r1) & base]
    for q in ["N", "E", "S", "W"]:
        sectors.append(quad[q] & (dist > r1) & (dist <= r2) & base)
    for q in ["N", "E", "S", "W"]:
        sectors.append(quad[q] & (dist > r2) & (dist <= r3) & base)
    return sectors


def _get_learned_locator(ckpt_path: str = _DEFAULT_LOCATOR_PATH, device=None):
    """Lazily load the trained ResNet-18 Fovea + Optic Disc locator."""
    if not os.path.exists(ckpt_path):
        return None, None, None
    import torch
    import torch.nn as nn
    from torchvision import models

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (ckpt_path, str(dev))
    if key in _LOCATOR_CACHE:
        return _LOCATOR_CACHE[key]

    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    img_size = int(ckpt.get("img_size", 256))
    net = models.resnet18(weights=None)
    net.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(net.fc.in_features, 128),
        nn.GELU(),
        nn.Linear(128, 4),
        nn.Sigmoid(),
    )
    # State dict may have 'net.' prefix from FoveaDiscLocator wrapper
    state = {k[4:] if k.startswith("net.") else k: v for k, v in ckpt["state"].items()}
    net.load_state_dict(state, strict=True)
    net.eval().to(dev)
    _LOCATOR_CACHE[key] = (net, dev, img_size)
    return net, dev, img_size


def find_fovea_and_disc_learned(img_bgr: np.ndarray, f_cx: float, f_cy: float, f_r: float,
                                ckpt_path: str = _DEFAULT_LOCATOR_PATH, device=None):
    """Predict (fovea_xy, disc_xy) in original image coordinates via the ResNet-18 locator."""
    net, dev, img_size = _get_learned_locator(ckpt_path, device=device)
    if net is None:
        return None, None
    import torch

    h, w = img_bgr.shape[:2]
    side = max(2, int(round(2.0 * f_r)))
    ox0 = int(round(f_cx - f_r))
    oy0 = int(round(f_cy - f_r))
    canvas = np.zeros((side, side, 3), dtype=img_bgr.dtype)
    sx0, sy0 = max(0, ox0), max(0, oy0)
    sx1, sy1 = min(w, ox0 + side), min(h, oy0 + side)
    canvas[sy0 - oy0:sy0 - oy0 + (sy1 - sy0), sx0 - ox0:sx0 - ox0 + (sx1 - sx0)] = img_bgr[sy0:sy1, sx0:sx1]

    rgb = cv2.cvtColor(cv2.resize(canvas, (img_size, img_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    x1 = (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0 - mean) / std
    x2 = (torch.from_numpy(np.ascontiguousarray(rgb[:, ::-1, :])).permute(2, 0, 1).float() / 255.0 - mean) / std

    with torch.no_grad():
        out = net(torch.stack([x1, x2]).to(dev)).cpu().numpy()
    p = 0.5 * (out[0] + np.array([1.0 - out[1, 0], out[1, 1], 1.0 - out[1, 2], out[1, 3]], dtype=np.float32))
    fovea = (float(p[0] * side + ox0), float(p[1] * side + oy0))
    disc = (float(p[2] * side + ox0), float(p[3] * side + oy0))
    return fovea, disc


def extract_regions(img_bgr: np.ndarray, out_size: int = 224,
                    use_learned_locator: bool = True, use_dfd_scale: bool = False, device=None):
    """Full pipeline -> (crops, sectors, meta).

    If use_learned_locator=True and models/fovea_disc_locator.pt exists, uses the
    ResNet-18 Fovea+Disc locator (2.9% FOV_r error on IDRiD vs 23.6% heuristic).
    If use_dfd_scale=True, calibrates ETDRS radii (0.5/1.5/3.0 mm) using the
    anatomical Disc-to-Fovea Distance (DFD ~= 4.5 mm).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    green = green_channel(img_bgr)
    fov, (f_cx, f_cy, f_r) = fov_mask(gray)

    fovea_l, disc_l = (None, None)
    if use_learned_locator:
        fovea_l, disc_l = find_fovea_and_disc_learned(img_bgr, f_cx, f_cy, f_r, device=device)

    if fovea_l is not None:
        fovea = fovea_l
        disc_x, disc_y = disc_l
        disc_d = float(math.hypot(disc_x - fovea[0], disc_y - fovea[1]) / 2.5)
        if use_dfd_scale:
            dfd = math.hypot(disc_x - fovea[0], disc_y - fovea[1])
            # Standard clinical ETDRS: 1mm / 3mm / 6mm diameters (radii 0.5 / 1.5 / 3.0 mm), DFD ~= 4.5 mm
            dfd_clamped = float(np.clip(dfd, 0.35 * f_r, 0.90 * f_r))
            r1 = dfd_clamped * (0.5 / 4.5)
            r2 = dfd_clamped * (1.5 / 4.5)
            r3 = dfd_clamped * (3.0 / 4.5)
            mode = "learned_dfd_mm"
        else:
            r1, r2, r3 = f_r * 0.22, f_r * 0.55, f_r * 0.95
            mode = "learned_fov_inscribed"
    else:
        disc_x, disc_y, disc_d, _ = find_disc(green, fov)
        fovea = find_fovea(green, fov, f_cx, f_cy, f_r)
        r1, r2, r3 = f_r * 0.22, f_r * 0.55, f_r * 0.95
        mode = "fov_inscribed"

    sectors = _sector_geometry(img_bgr.shape, fovea, r1, r2, r3, fov)
    crops = extract_sector_crops(img_bgr, sectors, out_size=out_size)
    meta = {
        "mode": mode,
        "disc": None if disc_x is None else (round(disc_x, 1), round(disc_y, 1), round(disc_d, 1)),
        "fovea": (round(fovea[0], 1), round(fovea[1], 1)),
        "fov": (round(f_cx, 1), round(f_cy, 1), round(f_r, 1)),
        "radii": (round(r1, 1), round(r2, 1), round(r3, 1)),
    }
    return crops, sectors, meta


def extract_sector_crops(img_bgr: np.ndarray, sector_m, out_size: int = 224):
    crops = []
    for m in sector_m:
        if m.sum() < 24:
            crops.append(np.zeros((out_size, out_size, 3), dtype=np.uint8))
            continue
        ys, xs = np.where(m)
        r0, r1 = ys.min(), ys.max() + 1
        c0, c1 = xs.min(), xs.max() + 1
        crop = img_bgr[r0:r1, c0:c1].copy()
        crop = crop * m[r0:r1, c0:c1, None]
        hgt, wid = crop.shape[:2]
        side = max(hgt, wid)
        pad_y = (side - hgt) // 2
        pad_x = (side - wid) // 2
        crop = np.pad(crop, ((pad_y, side - hgt - pad_y), (pad_x, side - wid - pad_x), (0, 0)),
                      mode="constant", constant_values=0)
        crops.append(cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA))
    return crops
