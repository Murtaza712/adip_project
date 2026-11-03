"""
VasculoGNN - Balanced Heterogeneous Graph Dataset Builder (Vessels + Lesions + Biomarkers)
===========================================================================================
Extracts 500 balanced graphs with full clinical multimodal feature fusion:
1. Vascular Centerline Graph: Nodes (bifurcations, tips), Edges (tortuosity tau, caliber W)
2. Morphological Lesion Biomarkers:
   - Microaneurysms (num_ma) via Black Top-Hat on smoothed Green channel
   - Hard Exudates (num_ex) via White Top-Hat on Green channel + Yellow color signature
3. Global Clinical Perfusion Suite:
   - Vessel Area Density (VD)
   - Vessel Length Density (VLD)
   - Box-Counting Fractal Dimension (Df)
   - Global Mean & Max Tortuosity (mean_tau, max_tau)
4. Balanced 80/20 Train/Test Split (400 train, 97-100 test).
"""

import os
import time
import cv2
import numpy as np
import pandas as pd
import networkx as nx
import scipy.ndimage as ndi
from skimage.morphology import disk, skeletonize, white_tophat, black_tophat
from skimage.filters import frangi
import torch
from torch_geometric.data import Data
import concurrent.futures

def box_count_fractal_dimension_2d(skeleton: np.ndarray) -> float:
    p = min(skeleton.shape)
    if p < 16:
        return 0.0
    n = 2**int(np.floor(np.log2(p)))
    z = skeleton[:n, :n]
    sizes = 2**np.arange(int(np.log2(n)), 1, -1)
    counts = []
    for s in sizes:
        c = 0
        for i in range(0, n, s):
            for j in range(0, n, s):
                if np.any(z[i:i+s, j:j+s]):
                    c += 1
        counts.append(c)
    if len(sizes) < 2 or any(x == 0 for x in counts):
        return 0.0
    coeffs = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)
    return float(coeffs[0])

def extract_heterogeneous_graph(img_bgr: np.ndarray, stage_label: int, filename: str = ""):
    h, w = img_bgr.shape[:2]
    scale = 1024.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    green = img_resized[:, :, 1]
    red = img_resized[:, :, 2]
    blue = img_resized[:, :, 0]
    
    fov = (gray > 18).astype(np.uint8)
    fov = cv2.erode(fov, disk(8))
    fov_area = int(fov.sum())
    if fov_area < 5000:
        return None
        
    # Phase 1: Optical Restoration
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    
    # Phase 2: Frangi Hessian Vessel Segmentation
    inv = (255 - clahe).astype(np.float32) / 255.0
    vesselness = frangi(inv, sigmas=np.arange(1.0, 3.6, 0.8), black_ridges=False) * fov
    th = np.percentile(vesselness[fov > 0], 94.0)
    bin_v = (vesselness > th).astype(np.uint8)
    
    n_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_v)
    clean = np.zeros_like(bin_v)
    for l in range(1, n_lbls):
        if stats[l, cv2.CC_STAT_AREA] >= 25:
            clean[lbls == l] = 1
            
    # Phase 3: Zhang-Suen Thinning & Global Biomarkers
    skel = skeletonize(clean > 0, method="zhang").astype(np.uint8)
    skel_pts = np.argwhere(skel > 0)
    if len(skel_pts) < 100:
        return None
        
    vd = (clean.sum() / fov_area) * 100.0
    vld = skel.sum() / fov_area
    df_val = box_count_fractal_dimension_2d(skel)
    edt = ndi.distance_transform_edt(clean)
    
    # Phase 4: Lesion Extraction (Microaneurysms + Hard Exudates)
    v_dil = cv2.dilate(clean, disk(3))
    
    # Dark Lesions (Microaneurysms)
    green_smooth = cv2.GaussianBlur(green, (5, 5), 1.0)
    b_top = black_tophat(green_smooth, disk(6)) * fov * (1 - v_dil)
    ma_bin = (b_top > 25).astype(np.uint8)
    n_ma, _, stats_ma, _ = cv2.connectedComponentsWithStats(ma_bin)
    num_ma = sum(1 for i in range(1, n_ma) if 3 <= stats_ma[i, cv2.CC_STAT_AREA] <= 50)
    
    # Bright Lesions (Hard Exudates)
    od_cand = (clahe > np.percentile(clahe[fov > 0], 99.2)).astype(np.uint8) * fov
    n_od, lbls_od, stats_od, _ = cv2.connectedComponentsWithStats(od_cand)
    od_mask = np.zeros_like(fov)
    if n_od > 1:
        largest = 1 + np.argmax(stats_od[1:, cv2.CC_STAT_AREA])
        if stats_od[largest, cv2.CC_STAT_AREA] >= 200:
            od_mask = cv2.dilate((lbls_od == largest).astype(np.uint8), disk(30))
            
    w_top = white_tophat(clahe, disk(9)) * fov * (1 - od_mask) * (1 - v_dil)
    yellow = np.logical_and.reduce([red > 140, green > 110, (red.astype(int) - blue.astype(int)) > 50]).astype(np.uint8)
    ex_bin = ((w_top * yellow) > 25).astype(np.uint8)
    n_ex, _, stats_ex, _ = cv2.connectedComponentsWithStats(ex_bin)
    num_ex = sum(1 for i in range(1, n_ex) if 6 <= stats_ex[i, cv2.CC_STAT_AREA] <= 150)
    
    # Phase 5: Crossing Number Node Parsing
    pad = np.pad(skel, 1, mode="constant")
    offsets = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    N_arr = np.zeros((len(skel_pts), 8), dtype=np.int32)
    for i, (dr, dc) in enumerate(offsets):
        N_arr[:, i] = pad[1 + skel_pts[:, 0] + dr, 1 + skel_pts[:, 1] + dc]
    diffs = np.abs(N_arr[:, [1, 2, 3, 4, 5, 6, 7, 0]] - N_arr)
    cn = 0.5 * np.sum(diffs, axis=1)
    
    cn_map = np.zeros_like(skel, dtype=np.float32)
    cn_map[skel_pts[:, 0], skel_pts[:, 1]] = cn
    node_pixels = np.logical_or(cn_map == 1, cn_map >= 3).astype(np.uint8)
    num_nodes, node_labels = cv2.connectedComponents(node_pixels)
    if num_nodes < 5:
        return None
        
    G = nx.Graph()
    node_pos = {}
    for i in range(1, num_nodes):
        pts = np.argwhere(node_labels == i)
        cy, cx = pts.mean(axis=0)
        G.add_node(i, x=cx, y=cy)
        node_pos[i] = (cx, cy)
        
    visited_edges = set()
    body_mask = (cn_map == 2).astype(np.uint8)
    
    for i in range(1, num_nodes):
        pts = np.argwhere(node_labels == i)
        for pr, pc in pts:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0: continue
                    nr, nc = pr + dr, pc + dc
                    if 0 <= nr < new_h and 0 <= nc < new_w:
                        nl = node_labels[nr, nc]
                        if nl > 0 and nl != i:
                            edge_pair = tuple(sorted((i, nl)))
                            if edge_pair not in visited_edges:
                                visited_edges.add(edge_pair)
                                chord = float(np.linalg.norm(np.array(node_pos[i]) - np.array(node_pos[nl])))
                                if chord >= 3.0:
                                    G.add_edge(i, nl, length=chord, chord=chord, tortuosity=1.0, caliber=float(edt[pr, pc]*2))
                        elif body_mask[nr, nc] == 1:
                            trail = [(pr, pc), (nr, nc)]
                            curr_r, curr_c = nr, nc
                            prev_r, prev_c = pr, pc
                            reached = None
                            while True:
                                found = False
                                for dr2 in [-1, 0, 1]:
                                    for dc2 in [-1, 0, 1]:
                                        if dr2 == 0 and dc2 == 0: continue
                                        next_r, next_c = curr_r + dr2, curr_c + dc2
                                        if 0 <= next_r < new_h and 0 <= next_c < new_w:
                                            if next_r == prev_r and next_c == prev_c: continue
                                            nl2 = node_labels[next_r, next_c]
                                            if nl2 > 0 and nl2 != i:
                                                reached = nl2
                                                trail.append((next_r, next_c))
                                                found = True; break
                                            elif body_mask[next_r, next_c] == 1 and (next_r, next_c) not in trail:
                                                trail.append((next_r, next_c))
                                                prev_r, prev_c = curr_r, curr_c
                                                curr_r, curr_c = next_r, next_c
                                                found = True; break
                                    if found: break
                                if not found or reached is not None: break
                                
                            if reached is not None:
                                edge_pair = tuple(sorted((i, reached)))
                                if edge_pair not in visited_edges:
                                    visited_edges.add(edge_pair)
                                    pts_arr = np.array(trail)
                                    seg_diffs = np.diff(pts_arr, axis=0)
                                    c_len = float(np.sum(np.sqrt(np.sum(seg_diffs**2, axis=1))))
                                    ch_len = max(float(np.linalg.norm(np.array(node_pos[i]) - np.array(node_pos[reached]))), 1.0)
                                    if c_len >= 3.0:
                                        tort = float(c_len / ch_len)
                                        cal = float(np.mean([edt[tr, tc]*2 for tr, tc in trail]))
                                        G.add_edge(i, reached, length=c_len, chord=ch_len, tortuosity=tort, caliber=cal)

    G.remove_nodes_from([n for n in G.nodes() if G.degree(n) == 0])
    if G.number_of_nodes() < 5 or G.number_of_edges() < 2:
        return None
        
    tortuosities = [d["tortuosity"] for _, _, d in G.edges(data=True)]
    mean_tau = float(np.mean(tortuosities)) if tortuosities else 1.0
    max_tau = float(np.max(tortuosities)) if tortuosities else 1.0
    
    # Phase 6: PyG Tensor Conversion with Global Multimodal Biomarkers
    cx_c, cy_c = new_w / 2.0, new_h / 2.0
    max_r = np.sqrt(cx_c**2 + cy_c**2)
    mapping = {old: new for new, old in enumerate(sorted(G.nodes()))}
    
    x_feats = []
    for old in sorted(G.nodes()):
        d = G.nodes[old]
        x_norm = d["x"] / new_w
        y_norm = d["y"] / new_h
        deg = float(G.degree(old))
        r_dist = np.sqrt((d["x"] - cx_c)**2 + (d["y"] - cy_c)**2) / max_r
        x_feats.append([x_norm, y_norm, deg, r_dist])
        
    e_idx, e_attr = [], []
    for u, v, d in G.edges(data=True):
        u_i, v_i = mapping[u], mapping[v]
        l_n = d["length"] / 100.0
        t_val = d["tortuosity"]
        cal_val = d["caliber"]
        e_idx.extend([[u_i, v_i], [v_i, u_i]])
        e_attr.extend([[l_n, t_val, cal_val], [l_n, t_val, cal_val]])
        
    x_t = torch.tensor(x_feats, dtype=torch.float)
    e_i = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
    e_a = torch.tensor(e_attr, dtype=torch.float)
    
    # Enrich node features with incident tortuosity & caliber
    N = x_t.shape[0]
    edge_src = e_i[0]
    tau = e_a[:, 1]
    cal = e_a[:, 2]
    tau_sum = torch.zeros(N).scatter_add_(0, edge_src, tau)
    cnt = torch.zeros(N).scatter_add_(0, edge_src, torch.ones_like(tau)).clamp(min=1)
    mean_node_tau = tau_sum / cnt
    cal_sum = torch.zeros(N).scatter_add_(0, edge_src, cal)
    mean_node_cal = cal_sum / cnt
    x_enriched = torch.cat([x_t, mean_node_tau.unsqueeze(1), mean_node_cal.unsqueeze(1)], dim=1)
    
    # Global multimodal biomarker vector (7 dimensions: VD, VLD, Df, MA_count, EX_count, mean_tau, max_tau)
    global_biomarkers = torch.tensor([
        vd / 10.0,            # Normalized VD
        vld * 50.0,           # Normalized VLD
        df_val,               # Fractal dimension
        min(num_ma, 200) / 50.0,  # Normalized Microaneurysm count
        min(num_ex, 300) / 50.0,  # Normalized Exudate count
        mean_tau,             # Mean tortuosity
        min(max_tau, 20.0) / 5.0  # Max branch tortuosity
    ], dtype=torch.float).unsqueeze(0)
    
    meta = {
        "filename": filename,
        "stage": stage_label,
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "VD": round(vd, 2),
        "VLD": round(vld, 4),
        "Df": round(df_val, 4),
        "num_ma": num_ma,
        "num_ex": num_ex,
        "mean_tau": round(mean_tau, 4),
        "max_tau": round(max_tau, 4)
    }
    
    graph_dict = {
        "x": x_enriched.numpy(),
        "edge_index": e_i.numpy(),
        "edge_attr": e_a.numpy(),
        "global_biomarkers": global_biomarkers.numpy(),
        "stage": int(stage_label)
    }
    return graph_dict, meta

def process_single_task(task_tuple):
    img_path, stage_label, aug_mode, orig_filename = task_tuple
    img = cv2.imread(img_path)
    if img is None:
        return None
        
    if aug_mode == "rot90":
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        tag = f"{orig_filename}_rot90"
    elif aug_mode == "rot180":
        img = cv2.rotate(img, cv2.ROTATE_180)
        tag = f"{orig_filename}_rot180"
    elif aug_mode == "rot270":
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        tag = f"{orig_filename}_rot270"
    elif aug_mode == "flip_h":
        img = cv2.flip(img, 1)
        tag = f"{orig_filename}_fliph"
    elif aug_mode == "flip_v":
        img = cv2.flip(img, 0)
        tag = f"{orig_filename}_flipv"
    else:
        tag = orig_filename
        
    return extract_heterogeneous_graph(img, stage_label, filename=tag)

def build_heterogeneous_dataset(csv_path="dataset/train_dr_5stage.csv", target_per_stage=100, max_workers=12):
    t_start = time.time()
    df = pd.read_csv(csv_path)
    tasks = []
    
    for stage_id in [0, 1, 2, 3, 4]:
        stage_df = df[df["stage"] == stage_id].copy()
        n_avail = len(stage_df)
        
        if n_avail >= target_per_stage:
            sample_df = stage_df.sample(n=target_per_stage, random_state=42)
            for _, r in sample_df.iterrows():
                tasks.append((r["filepath"], stage_id, "none", r["filename"]))
        else:
            for _, r in stage_df.iterrows():
                tasks.append((r["filepath"], stage_id, "none", r["filename"]))
            deficit = target_per_stage - n_avail
            aug_modes = ["rot90", "rot180", "rot270", "flip_h", "flip_v"]
            mode_idx = 0
            while deficit > 0:
                for _, r in stage_df.iterrows():
                    tasks.append((r["filepath"], stage_id, aug_modes[mode_idx % len(aug_modes)], r["filename"]))
                    deficit -= 1
                    if deficit == 0:
                        break
                mode_idx += 1

    print(f"\n[Heterogeneous Dataset Builder: Scheduling {len(tasks)} tasks across {max_workers} CPU cores]")
    print(f"Features: Vascular Graph + Microaneurysms + Hard Exudates + Global Perfusion Biomarkers")
    
    extracted = {0: [], 1: [], 2: [], 3: [], 4: []}
    metadata = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_task, t): t for t in tasks}
        completed = 0
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            completed += 1
            if res is not None:
                g_dict, meta = res
                pyg_data = Data(
                    x=torch.from_numpy(g_dict["x"]),
                    edge_index=torch.from_numpy(g_dict["edge_index"]),
                    edge_attr=torch.from_numpy(g_dict["edge_attr"]),
                    global_biomarkers=torch.from_numpy(g_dict["global_biomarkers"]),
                    y=torch.tensor([g_dict["stage"]], dtype=torch.long),
                    y_bin=torch.tensor([0 if g_dict["stage"] == 0 else 1], dtype=torch.long)
                )
                stg = meta["stage"]
                if len(extracted[stg]) < target_per_stage:
                    extracted[stg].append(pyg_data)
                    metadata.append(meta)
            if completed % 50 == 0 or completed == len(tasks):
                total_got = sum(len(v) for v in extracted.values())
                print(f"Extraction Progress: [{completed}/{len(tasks)}] finished | Graphs: {total_got}/500 ({total_got/500*100:.1f}%)")
                
    train_graphs = []
    test_graphs = []
    
    np.random.seed(42)
    for s in [0, 1, 2, 3, 4]:
        g_list = extracted[s]
        np.random.shuffle(g_list)
        train_graphs.extend(g_list[:80])
        test_graphs.extend(g_list[80:100])
        
    os.makedirs("dataset", exist_ok=True)
    train_path = "dataset/retinal_graphs_train.pt"
    test_path = "dataset/retinal_graphs_test.pt"
    summary_path = "dataset/retinal_graphs_summary.csv"
    
    torch.save(train_graphs, train_path)
    torch.save(test_graphs, test_path)
    pd.DataFrame(metadata).to_csv(summary_path, index=False)
    
    elapsed = time.time() - t_start
    print(f"\n[OK] Saved Training Dataset to: {train_path} ({os.path.getsize(train_path)/1024/1024:.2f} MB)")
    print(f"[OK] Saved Testing Dataset to:  {test_path} ({os.path.getsize(test_path)/1024/1024:.2f} MB)")
    print(f"[OK] Saved Metadata Summary to: {summary_path}")
    print(f"[OK] Total Execution Time:     {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)\n")

if __name__ == "__main__":
    build_heterogeneous_dataset()
