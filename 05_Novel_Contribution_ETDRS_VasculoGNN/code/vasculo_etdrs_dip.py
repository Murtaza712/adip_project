"""
vasculo_etdrs_dip.py
====================
High-Resolution Classical DIP -> Heterogeneous Vessel + Lesion Graph with
Fovea-Centered ETDRS 9-Sector Node Tagging.

Pipeline for each raw fundus scan:
1. Tight FOV Crop & Scale Normalization:
   Crops out black borders around the circular fundus and normalizes to
   `target_size x target_size` (default 1024x1024) so DIP filter radii are
   physically consistent across mixed 640px-4288px APTOS cameras.
2. ETDRS 9-Sector Grid (reusing 04_Novel_Contribution_RegionPanel/code/etdrs_grid.py):
   Localizes the fovea and assigns every pixel (x, y) a sector ID in {0..8}.
3. Intact Vascular Skeleton & Crossing Number (Cn) Graph:
   Green channel -> CLAHE -> Multiscale Frangi Hessian -> Zhang-Suen skeleton
   -> bifurcation/endpoint nodes + edges with arc-chord tortuosity & caliber.
4. Explicit Morphological Lesion Nodes:
   - Dark lesions (microaneurysms / dot hemorrhages) via Black Top-Hat.
   - Bright lesions (hard exudates) via White Top-Hat + yellow color gate.
   Lesions are added as actual graph nodes connected to nearest vessel nodes.
5. PyG Data Export:
   Returns an intact heterogeneous graph where every node carries its ETDRS
   sector ID (`sector_id in 0..8`) for downstream GATv2 + Sector MIL Pooling.
"""

import os
import sys
import cv2
import numpy as np
import networkx as nx
import scipy.ndimage as ndi
from skimage.filters import sato
from skimage.morphology import disk, skeletonize
import torch
from torch_geometric.data import Data

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CODE_DIR))
REGION_PANEL_CODE = os.path.join(REPO_ROOT, "04_Novel_Contribution_RegionPanel", "code")
if REGION_PANEL_CODE not in sys.path:
    sys.path.insert(0, REGION_PANEL_CODE)

from etdrs_grid import find_disc, find_fovea, _sector_geometry, SECTOR_NAMES


def normalize_fov_crop(img_bgr: np.ndarray, target_size: int = 1024):
    """Tight-crop to the circular fundus FOV and resize to a uniform square."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    raw_fov = (gray > 15).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(raw_fov)
    if n_lbl <= 1:
        return None, None, None

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[largest]
    if area < 2500 or w < 32 or h < 32:
        return None, None, None

    # Square pad around the FOV bounding box so aspect ratio is never distorted
    crop_bgr = img_bgr[y : y + h, x : x + w]
    side = max(w, h)
    pad_top = (side - h) // 2
    pad_left = (side - w) // 2
    sq_bgr = np.pad(
        crop_bgr,
        ((pad_top, side - h - pad_top), (pad_left, side - w - pad_left), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    resized = cv2.resize(sq_bgr, (target_size, target_size), interpolation=cv2.INTER_AREA)

    # Recompute clean eroded FOV mask on the normalized frame
    gray_norm = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    fov = (gray_norm > 15).astype(np.uint8)
    fov = cv2.erode(fov, disk(max(5, target_size // 128)))
    ys, xs = np.where(fov > 0)
    if len(xs) < 5000:
        return None, None, None

    f_cx, f_cy = float(xs.mean()), float(ys.mean())
    f_r = float(max(xs.max() - xs.min(), ys.max() - ys.min())) / 2.0
    return resized, fov, (f_cx, f_cy, f_r)


def box_count_fractal_dimension_2d(skeleton: np.ndarray) -> float:
    """Compute 2D box-counting fractal dimension Df of the binary skeleton."""
    p = min(skeleton.shape)
    if p < 16:
        return 0.0
    n = 2 ** int(np.floor(np.log2(p)))
    z = skeleton[:n, :n]
    sizes = 2 ** np.arange(int(np.log2(n)), 1, -1)
    counts = []
    for s in sizes:
        reshaped = z.reshape(n // s, s, n // s, s)
        counts.append(int(np.any(reshaped, axis=(1, 3)).sum()))
    if len(sizes) < 2 or any(c == 0 for c in counts):
        return 0.0
    coeffs = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)
    return float(coeffs[0])


def _extract_vessel_skeleton(green: np.ndarray, fov: np.ndarray):
    """Segment continuous vessels via highlight-clamped Black Top-Hat + Sato tubeness."""
    # Clamp bright disc/exudates and use Black Top-Hat so step edges never form fake rim arcs
    g_cap = np.percentile(green[fov > 0], 88.0)
    g_clamped = np.minimum(green, g_cap).astype(np.uint8)
    k_bth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bth = cv2.morphologyEx(g_clamped, cv2.MORPH_BLACKHAT, k_bth)
    clahe_bth = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(bth)
    smooth = cv2.GaussianBlur(clahe_bth, (3, 3), 0.8).astype(np.float32) / 255.0
    vesselness = sato(smooth, sigmas=(1.5, 2.3, 3.1, 4.0), black_ridges=False) * fov

    fov_vals = vesselness[fov > 0]
    ref_max = max(float(np.percentile(fov_vals, 99.5)), 1e-6)
    v_norm = np.clip(vesselness / ref_max, 0.0, 1.0)

    # Hysteresis thresholding: bridge fainter vessel segments connected to strong trunks
    th_strong = max(float(np.percentile(v_norm[fov > 0], 94.5)), 0.05)
    th_weak = max(float(np.percentile(v_norm[fov > 0], 91.5)), 0.025)
    strong = v_norm > th_strong
    weak = (v_norm > th_weak).astype(np.uint8)

    n_w, lbls_w = cv2.connectedComponents(weak)
    seed_labels = np.unique(lbls_w[strong])
    keep = np.zeros(n_w, dtype=bool)
    keep[seed_labels] = True
    keep[0] = False
    hyst = keep[lbls_w].astype(np.uint8)

    # Seal 1-2 px capillary gaps before removing tiny isolated noise blobs
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hyst = cv2.morphologyEx(hyst, cv2.MORPH_CLOSE, k_close) * fov

    n_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(hyst)
    clean = np.zeros_like(hyst)
    for l in range(1, n_lbls):
        if stats[l, cv2.CC_STAT_AREA] >= 35:
            clean[lbls == l] = 1

    skel = skeletonize(clean > 0, method="zhang").astype(np.uint8)
    return clean, skel


def _extract_lesions(
    img_bgr: np.ndarray,
    clahe: np.ndarray,
    fov: np.ndarray,
    clean_vessels: np.ndarray,
    disc_info=None,
):
    """Detect dark lesions (microaneurysms) and bright lesions (hard exudates)."""
    green = img_bgr[:, :, 1]
    red = img_bgr[:, :, 2]
    blue = img_bgr[:, :, 0]

    # Erode FOV inside the camera rim so border vignette artifacts never trigger lesions
    lesion_fov = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    v_dil = cv2.dilate(clean_vessels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    # Dark lesions: OpenCV Black Top-Hat on CLAHE (contrast-invariant across cameras)
    clahe_smooth = cv2.GaussianBlur(clahe, (5, 5), 1.0)
    k_ma = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    b_top = cv2.morphologyEx(clahe_smooth, cv2.MORPH_BLACKHAT, k_ma) * lesion_fov * (1 - v_dil)
    ma_bin = (b_top > 25).astype(np.uint8)
    n_ma, _, stats_ma, cents_ma = cv2.connectedComponentsWithStats(ma_bin)

    dark_lesions = []
    for i in range(1, n_ma):
        area = float(stats_ma[i, cv2.CC_STAT_AREA])
        w_box = max(float(stats_ma[i, cv2.CC_STAT_WIDTH]), 1.0)
        h_box = max(float(stats_ma[i, cv2.CC_STAT_HEIGHT]), 1.0)
        aspect = max(w_box / h_box, h_box / w_box)
        # Compact circular/oval dot filter rejects elongated vessel fragments
        if 5.0 <= area <= 140.0 and aspect <= 2.2:
            cx, cy = float(cents_ma[i][0]), float(cents_ma[i][1])
            ix, iy = int(round(cx)), int(round(cy))
            contrast = float(b_top[iy, ix]) / 255.0
            dark_lesions.append((cx, cy, area, contrast))

    # Bright lesions: mask out optic disc + peripapillary halo cleanly
    od_mask = np.zeros_like(fov)
    if disc_info is not None and disc_info[0] is not None:
        dx, dy, dd = disc_info
        cv2.circle(od_mask, (int(round(dx)), int(round(dy))), int(round(dd * 0.95)), 1, -1)
    od_cand = (clahe > np.percentile(clahe[fov > 0], 99.4)).astype(np.uint8) * fov
    n_od, lbls_od, stats_od, _ = cv2.connectedComponentsWithStats(od_cand)
    if n_od > 1:
        largest = 1 + int(np.argmax(stats_od[1:, cv2.CC_STAT_AREA]))
        if stats_od[largest, cv2.CC_STAT_AREA] >= 180:
            od_blob = cv2.dilate((lbls_od == largest).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81)))
            od_mask = np.maximum(od_mask, od_blob)

    # Exposure-normalized White Top-Hat on raw green catches exudates on dimmer cameras
    k_ex = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    w_raw = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, k_ex) * lesion_fov * (1 - od_mask) * (1 - v_dil)
    g_med = max(float(np.median(green[fov > 0])), 20.0)
    th_w = max(25.0, 0.38 * g_med)
    yellow_gate = (
        (green > g_med * 1.35)
        & (red > green)
        & ((red.astype(np.int16) - blue.astype(np.int16)) > 40)
    )
    ex_bin = ((w_raw > th_w) & yellow_gate).astype(np.uint8)
    n_ex, _, stats_ex, cents_ex = cv2.connectedComponentsWithStats(ex_bin)

    bright_lesions = []
    for i in range(1, n_ex):
        area = float(stats_ex[i, cv2.CC_STAT_AREA])
        if 6.0 <= area <= 300.0:
            cx, cy = float(cents_ex[i][0]), float(cents_ex[i][1])
            ix, iy = int(round(cx)), int(round(cy))
            contrast = float(w_raw[iy, ix]) / 255.0
            bright_lesions.append((cx, cy, area, contrast))

    return dark_lesions, bright_lesions


def _parse_vessel_graph(skel: np.ndarray, clean_vessels: np.ndarray):
    """Parse 1-px vessel skeleton into bifurcation/tip nodes and tortuous edges."""
    h, w = skel.shape
    skel_pts = np.argwhere(skel > 0)
    if len(skel_pts) < 50:
        return nx.Graph(), {}, 0.0

    edt = ndi.distance_transform_edt(clean_vessels)
    pad = np.pad(skel, 1, mode="constant")
    offsets = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    n_arr = np.zeros((len(skel_pts), 8), dtype=np.int32)
    for i, (dr, dc) in enumerate(offsets):
        n_arr[:, i] = pad[1 + skel_pts[:, 0] + dr, 1 + skel_pts[:, 1] + dc]
    diffs = np.abs(n_arr[:, [1, 2, 3, 4, 5, 6, 7, 0]] - n_arr)
    cn = 0.5 * np.sum(diffs, axis=1)

    cn_map = np.zeros_like(skel, dtype=np.float32)
    cn_map[skel_pts[:, 0], skel_pts[:, 1]] = cn
    node_pixels = np.logical_or(cn_map == 1, cn_map >= 3).astype(np.uint8)
    num_nodes, node_labels, _, centroids = cv2.connectedComponentsWithStats(node_pixels)
    nz_r, nz_c = np.nonzero(node_labels)
    if len(nz_r) == 0:
        return nx.Graph(), {}, 0.0

    nz_lbl = node_labels[nz_r, nz_c]
    order = np.argsort(nz_lbl, kind="mergesort")
    nz_r, nz_c, nz_lbl = nz_r[order], nz_c[order], nz_lbl[order]
    splits = np.flatnonzero(np.diff(nz_lbl)) + 1
    groups_r = np.split(nz_r, splits)
    groups_c = np.split(nz_c, splits)
    unique_lbls = nz_lbl[np.r_[0, splits]]
    node_pts = {
        int(lbl): list(zip(gr.tolist(), gc.tolist()))
        for lbl, gr, gc in zip(unique_lbls, groups_r, groups_c)
    }

    G = nx.Graph()
    node_pos = {}
    for i in range(1, num_nodes):
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        G.add_node(i, x=cx, y=cy, ntype=0, area=0.0, contrast=0.0)
        node_pos[i] = (cx, cy)

    visited_edges = set()
    body_mask = (cn_map == 2).astype(np.uint8)

    for i in range(1, num_nodes):
        pts = node_pts.get(i, ())
        for pr, pc in pts:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = pr + dr, pc + dc
                    if not (0 <= nr < h and 0 <= nc < w):
                        continue
                    nl = int(node_labels[nr, nc])
                    if nl > 0 and nl != i:
                        pair = tuple(sorted((i, nl)))
                        if pair not in visited_edges:
                            visited_edges.add(pair)
                            chord = float(np.hypot(node_pos[i][0] - node_pos[nl][0], node_pos[i][1] - node_pos[nl][1]))
                            if chord >= 3.0:
                                G.add_edge(i, nl, length=chord, tortuosity=1.0, caliber=float(edt[pr, pc] * 2.0), etype=0)
                    elif body_mask[nr, nc] == 1:
                        trail = [(pr, pc), (nr, nc)]
                        trail_set = {(pr, pc), (nr, nc)}
                        curr_r, curr_c = nr, nc
                        prev_r, prev_c = pr, pc
                        reached = None
                        while True:
                            found = False
                            for dr2 in (-1, 0, 1):
                                for dc2 in (-1, 0, 1):
                                    if dr2 == 0 and dc2 == 0:
                                        continue
                                    next_r, next_c = curr_r + dr2, curr_c + dc2
                                    if not (0 <= next_r < h and 0 <= next_c < w):
                                        continue
                                    if next_r == prev_r and next_c == prev_c:
                                        continue
                                    nl2 = int(node_labels[next_r, next_c])
                                    if nl2 > 0 and nl2 != i:
                                        reached = nl2
                                        trail.append((next_r, next_c))
                                        found = True
                                        break
                                    elif body_mask[next_r, next_c] == 1 and (next_r, next_c) not in trail_set:
                                        trail.append((next_r, next_c))
                                        trail_set.add((next_r, next_c))
                                        prev_r, prev_c = curr_r, curr_c
                                        curr_r, curr_c = next_r, next_c
                                        found = True
                                        break
                                if found:
                                    break
                            if not found or reached is not None:
                                break

                        if reached is not None:
                            pair = tuple(sorted((i, reached)))
                            if pair not in visited_edges:
                                visited_edges.add(pair)
                                pts_arr = np.array(trail, dtype=np.float32)
                                seg_diffs = np.diff(pts_arr, axis=0)
                                c_len = float(np.sum(np.sqrt(np.sum(seg_diffs ** 2, axis=1))))
                                ch_len = max(
                                    float(np.hypot(node_pos[i][0] - node_pos[reached][0], node_pos[i][1] - node_pos[reached][1])),
                                    1.0,
                                )
                                if c_len >= 3.0:
                                    tort = float(c_len / ch_len)
                                    cal = float(np.mean([edt[tr, tc] * 2.0 for tr, tc in trail]))
                                    G.add_edge(i, reached, length=c_len, tortuosity=tort, caliber=cal, etype=0)

    G.remove_nodes_from([n for n in list(G.nodes()) if G.degree(n) == 0])
    df_val = box_count_fractal_dimension_2d(skel)
    return G, {n: (G.nodes[n]["x"], G.nodes[n]["y"]) for n in G.nodes()}, df_val


def _assign_sector(x: float, y: float, sector_masks: list, fovea: tuple) -> int:
    """Return ETDRS sector index (0..8) for pixel coordinate (x, y)."""
    h, w = sector_masks[0].shape
    ix = int(np.clip(round(x), 0, w - 1))
    iy = int(np.clip(round(y), 0, h - 1))
    for s_idx, mask in enumerate(sector_masks):
        if mask[iy, ix]:
            return s_idx

    # Peripheral points just outside 0.95*f_r belong to their outer-ring quadrant (5..8)
    ang = float(np.arctan2(y - fovea[1], x - fovea[0]))
    if -3 * np.pi / 4 < ang <= -np.pi / 4:
        return 5  # outer_N
    if abs(ang) < np.pi / 4:
        return 6  # outer_E
    if np.pi / 4 <= ang < 3 * np.pi / 4:
        return 7  # outer_S
    return 8      # outer_W


def _find_fovea_anatomical(
    green_256: np.ndarray,
    fov_256: np.ndarray,
    cx_256: float,
    cy_256: float,
    r_256: float,
    disc_info_256,
):
    """Locate the macula using illumination shade-correction + optic-disc prior."""
    h, w = green_256.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Remove slow camera vignette shading so peripheral shadows don't beat the macula
    bg = cv2.GaussianBlur(green_256.astype(np.float32), (61, 61), 0)
    mac_response = cv2.GaussianBlur(bg - green_256.astype(np.float32), (17, 17), 0)

    if disc_info_256 is not None:
        dx, dy, dd = disc_info_256
        sign = 1.0 if dx < cx_256 else -1.0
        prior_x = 0.5 * (cx_256 + (dx + sign * 2.8 * dd))
        prior_y = 0.5 * (cy_256 + (dy + 0.20 * dd))
        search_r = 0.32 * r_256
        not_disc = np.hypot(xx - dx, yy - dy) > 1.2 * dd
    else:
        prior_x, prior_y = cx_256, cy_256
        search_r = 0.35 * r_256
        not_disc = np.ones((h, w), dtype=bool)

    inner_fov = cv2.erode(fov_256, np.ones((15, 15), np.uint8)) > 0
    dist_prior = np.hypot(xx - prior_x, yy - prior_y)
    search = (dist_prior <= search_r) & inner_fov & not_disc
    if not search.any():
        return find_fovea(green_256, fov_256, cx_256, cy_256, r_256)

    # Smooth Gaussian weighting prefers dark macular centers near the anatomical prior
    weight = np.exp(-0.5 * (dist_prior / max(0.18 * r_256, 1.0)) ** 2)
    score_map = np.where(search, mac_response * weight, -1e9)
    best_idx = int(np.argmax(score_map))
    fy, fx = divmod(best_idx, w)
    return float(fx), float(fy)


def extract_etdrs_heterogeneous_graph(
    img_bgr: np.ndarray,
    binary_label: int,
    diagnosis: int,
    id_code: str = "",
    target_size: int = 1024,
    return_debug: bool = False,
):
    """Extract an intact high-res vessel + lesion PyG graph tagged with ETDRS sectors."""
    norm_bgr, fov, fov_geom = normalize_fov_crop(img_bgr, target_size=target_size)
    if norm_bgr is None:
        return None

    f_cx, f_cy, f_r = fov_geom
    fov_area = int(fov.sum())
    green = norm_bgr[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)

    # 1. ETDRS 9-sector masks: locate disc + fovea at 256px using shade-corrected prior
    etdrs_scale = 256.0 / target_size
    green_256 = cv2.resize(green, (256, 256), interpolation=cv2.INTER_AREA)
    fov_256 = cv2.resize(fov, (256, 256), interpolation=cv2.INTER_NEAREST)
    dx_s, dy_s, dd_s, disc_ok = find_disc(green_256, fov_256)
    disc_info_256 = (dx_s, dy_s, dd_s) if disc_ok else None
    disc_info = (dx_s / etdrs_scale, dy_s / etdrs_scale, dd_s / etdrs_scale) if disc_ok else None

    fx_s, fy_s = _find_fovea_anatomical(
        green_256, fov_256, f_cx * etdrs_scale, f_cy * etdrs_scale, f_r * etdrs_scale, disc_info_256
    )
    fovea = (fx_s / etdrs_scale, fy_s / etdrs_scale)
    r1, r2, r3 = f_r * 0.22, f_r * 0.55, f_r * 0.95
    sector_masks = _sector_geometry(norm_bgr.shape, fovea, r1, r2, r3, fov)

    # 2. Vascular skeleton + topological graph
    clean_v, skel = _extract_vessel_skeleton(green, fov)
    G, vessel_pos, df_val = _parse_vessel_graph(skel, clean_v)
    if G.number_of_nodes() < 5 or G.number_of_edges() < 2:
        return None

    # 3. Actual morphological lesion nodes (microaneurysms & hard exudates)
    dark_lesions, bright_lesions = _extract_lesions(norm_bgr, clahe, fov, clean_v, disc_info=disc_info)
    next_id = max(G.nodes()) + 1

    vessel_ids = list(vessel_pos.keys())
    vessel_xy = np.array([vessel_pos[nid] for nid in vessel_ids], dtype=np.float32)
    max_connect_dist = 0.20 * f_r

    def _add_lesion_nodes(lesions, ntype):
        nonlocal next_id
        # Cap extreme noise to keep graph compact
        for lx, ly, area, contrast in lesions[:250]:
            lid = next_id
            next_id += 1
            G.add_node(lid, x=lx, y=ly, ntype=ntype, area=area, contrast=contrast)
            dists = np.hypot(vessel_xy[:, 0] - lx, vessel_xy[:, 1] - ly)
            nearest_idx = np.argsort(dists)[:3]
            connected = False
            for idx in nearest_idx:
                d = float(dists[idx])
                if d <= max_connect_dist:
                    G.add_edge(lid, vessel_ids[idx], length=d, tortuosity=1.0, caliber=0.0, etype=1)
                    connected = True
            if not connected and len(nearest_idx) > 0:
                idx = int(nearest_idx[0])
                G.add_edge(lid, vessel_ids[idx], length=float(dists[idx]), tortuosity=1.0, caliber=0.0, etype=1)

    _add_lesion_nodes(dark_lesions, ntype=1)
    _add_lesion_nodes(bright_lesions, ntype=2)

    # 4. Global biomarkers
    vd = (clean_v.sum() / fov_area) * 100.0
    vld = skel.sum() / fov_area
    v_torts = [d["tortuosity"] for _, _, d in G.edges(data=True) if d["etype"] == 0]
    mean_tau = float(np.mean(v_torts)) if v_torts else 1.0
    max_tau = float(np.max(v_torts)) if v_torts else 1.0

    # 5. Build PyG tensors
    sorted_nodes = sorted(G.nodes())
    mapping = {old: new for new, old in enumerate(sorted_nodes)}
    fx, fy = fovea

    x_feats = []
    sector_ids = []
    for old in sorted_nodes:
        d = G.nodes[old]
        nx_coord = d["x"] / target_size
        ny_coord = d["y"] / target_size
        fovea_dist = float(np.hypot(d["x"] - fx, d["y"] - fy) / max(f_r, 1.0))
        deg = float(G.degree(old))
        ntype = d["ntype"]
        is_v = 1.0 if ntype == 0 else 0.0
        is_ma = 1.0 if ntype == 1 else 0.0
        is_ex = 1.0 if ntype == 2 else 0.0
        area_norm = d["area"] / 100.0
        contrast = d["contrast"]
        x_feats.append([is_v, is_ma, is_ex, nx_coord, ny_coord, fovea_dist, deg, area_norm, contrast])
        sector_ids.append(_assign_sector(d["x"], d["y"], sector_masks, fovea))

    e_idx, e_attr = [], []
    for u, v, d in G.edges(data=True):
        ui, vi = mapping[u], mapping[v]
        feat = [
            d["length"] / 100.0,
            d["tortuosity"],
            d["caliber"],
            1.0 if d["etype"] == 0 else 0.0,  # vessel-vessel edge
            1.0 if d["etype"] == 1 else 0.0,  # lesion-vessel edge
        ]
        e_idx.extend([[ui, vi], [vi, ui]])
        e_attr.extend([feat, feat])

    x_t = torch.tensor(x_feats, dtype=torch.float32)
    e_i = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
    e_a = torch.tensor(e_attr, dtype=torch.float32)

    # Enrich every node with mean incident tortuosity & caliber
    n_nodes = x_t.shape[0]
    src = e_i[0]
    cnt = torch.zeros(n_nodes).scatter_add_(0, src, torch.ones(src.shape[0])).clamp(min=1.0)
    mean_node_tau = torch.zeros(n_nodes).scatter_add_(0, src, e_a[:, 1]) / cnt
    mean_node_cal = torch.zeros(n_nodes).scatter_add_(0, src, e_a[:, 2]) / cnt
    x_full = torch.cat([x_t, mean_node_tau.unsqueeze(1), mean_node_cal.unsqueeze(1)], dim=1)  # (N, 11)

    global_biomarkers = torch.tensor(
        [
            vd / 10.0,
            vld * 50.0,
            df_val,
            len(dark_lesions) / 50.0,
            len(bright_lesions) / 50.0,
            mean_tau,
            max_tau / 10.0,
        ],
        dtype=torch.float32,
    ).unsqueeze(0)

    data = Data(
        x=x_full,
        edge_index=e_i,
        edge_attr=e_a,
        sector_id=torch.tensor(sector_ids, dtype=torch.long),
        global_biomarkers=global_biomarkers,
        y=torch.tensor([int(binary_label)], dtype=torch.long),
        diagnosis=torch.tensor([int(diagnosis)], dtype=torch.long),
        id_code=id_code,
    )

    if return_debug:
        debug = {
            "norm_bgr": norm_bgr,
            "clahe": clahe,
            "fov": fov,
            "fovea": fovea,
            "radii": (r1, r2, r3),
            "sector_masks": sector_masks,
            "clean_vessels": clean_v,
            "skeleton": skel,
            "dark_lesions": dark_lesions,
            "bright_lesions": bright_lesions,
            "graph": G,
            "vd": vd,
            "vld": vld,
            "df": df_val,
            "mean_tau": mean_tau,
        }
        return data, debug
    return data
