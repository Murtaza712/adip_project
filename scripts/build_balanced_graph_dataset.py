"""
VasculoGNN - Balanced 500-Graph Dataset Builder (Multiprocessing on CPU)
=======================================================================
Constructs a balanced 500-graph dataset (100 per stage across Stages 0, 1, 2, 3, 4):
- Stage 0 (Normal): 100 unique patient scans
- Stage 1 (Mild NPDR): 100 unique patient scans
- Stage 2 (Moderate NPDR): 100 unique patient scans
- Stage 3 (Severe NPDR): 100 balanced scans (real + DIP rotational augmentation)
- Stage 4 (Proliferative DR): 100 balanced scans (real + DIP rotational augmentation)

Stratified 80/20 Split:
- Training: 400 graphs (80 per stage) -> dataset/retinal_graphs_train.pt
- Testing:  100 graphs (20 per stage) -> dataset/retinal_graphs_test.pt
"""

import os
import time
import cv2
import numpy as np
import pandas as pd
import networkx as nx
import scipy.ndimage as ndi
from skimage.morphology import disk, skeletonize
from skimage.filters import frangi
import torch
from torch_geometric.data import Data
import concurrent.futures

def extract_graph_from_array(img_bgr: np.ndarray, stage_label: int, filename: str = ""):
    """Extracts an anatomical vascular graph and PyG Data object from a BGR image array."""
    h, w = img_bgr.shape[:2]
    scale = 1024.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    green = img_resized[:, :, 1]
    
    # 1. FOV Mask
    fov = (gray > 18).astype(np.uint8)
    fov = cv2.erode(fov, disk(8))
    if fov.sum() < 5000:
        return None
        
    # 2. Phase 1: Optical Restoration (CLAHE beta=2.0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    
    # 3. Phase 2: Multiscale Frangi Hessian
    inv = (255 - clahe).astype(np.float32) / 255.0
    vesselness = frangi(inv, sigmas=np.arange(1.0, 3.6, 0.8), black_ridges=False) * fov
    th = np.percentile(vesselness[fov > 0], 94.0)
    bin_vessels = (vesselness > th).astype(np.uint8)
    
    # Area opening
    n_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_vessels)
    clean = np.zeros_like(bin_vessels)
    for l in range(1, n_lbls):
        if stats[l, cv2.CC_STAT_AREA] >= 25:
            clean[lbls == l] = 1
            
    # 4. Phase 3: Zhang-Suen Thinning
    skel = skeletonize(clean > 0, method="zhang").astype(np.uint8)
    skel_pts = np.argwhere(skel > 0)
    if len(skel_pts) < 100:
        return None
        
    edt = ndi.distance_transform_edt(clean)
    
    # 5. Crossing Number Node Parsing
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
        
    # Build NetworkX Graph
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

    # Prune isolated nodes
    G.remove_nodes_from([n for n in G.nodes() if G.degree(n) == 0])
    if G.number_of_nodes() < 5 or G.number_of_edges() < 2:
        return None
        
    # PyG Data Conversion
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
        
    pyg_data = Data(
        x=torch.tensor(x_feats, dtype=torch.float),
        edge_index=torch.tensor(e_idx, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(e_attr, dtype=torch.float),
        y=torch.tensor([stage_label], dtype=torch.long)
    )
    
    t_vals = [d["tortuosity"] for _, _, d in G.edges(data=True)]
    metadata = {
        "filename": filename,
        "stage": stage_label,
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "mean_tortuosity": round(float(np.mean(t_vals)), 4) if t_vals else 1.0,
        "max_tortuosity": round(float(np.max(t_vals)), 4) if t_vals else 1.0
    }
    
    return pyg_data, metadata

def process_single_task(task_tuple):
    """Worker task executing graph extraction on an image or augmented image."""
    img_path, stage_label, aug_mode, orig_filename = task_tuple
    img = cv2.imread(img_path)
    if img is None:
        return None
        
    # Apply DIP geometric augmentation if requested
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
        img = cv2.flip(img, 1) # horizontal flip (left/right eye symmetry)
        tag = f"{orig_filename}_fliph"
    elif aug_mode == "flip_v":
        img = cv2.flip(img, 0)
        tag = f"{orig_filename}_flipv"
    else:
        tag = orig_filename
        
    return extract_graph_from_array(img, stage_label, filename=tag)

def build_balanced_dataset(csv_path="dataset/train_dr_5stage.csv", target_per_stage=100, max_workers=12):
    t_start = time.time()
    df = pd.read_csv(csv_path)
    
    tasks = []
    
    for stage_id in [0, 1, 2, 3, 4]:
        stage_df = df[df["stage"] == stage_id].copy()
        n_avail = len(stage_df)
        
        if n_avail >= target_per_stage:
            # Randomly sample exactly target_per_stage unique images
            sample_df = stage_df.sample(n=target_per_stage, random_state=42)
            for _, r in sample_df.iterrows():
                tasks.append((r["filepath"], stage_id, "none", r["filename"]))
        else:
            # Use all available real images
            for _, r in stage_df.iterrows():
                tasks.append((r["filepath"], stage_id, "none", r["filename"]))
            # Augment remaining deficit using DIP rotations & flips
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

    print(f"=================================================================")
    print(f"Scheduled {len(tasks)} graph extraction tasks across 12 CPU cores...")
    print(f"Target: Exactly {target_per_stage} graphs per stage x 5 stages = {target_per_stage*5} graphs")
    print(f"=================================================================")
    
    extracted_graphs = {0: [], 1: [], 2: [], 3: [], 4: []}
    metadata_records = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_task, t): t for t in tasks}
        completed = 0
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            completed += 1
            if res is not None:
                pyg_data, meta = res
                stg = meta["stage"]
                if len(extracted_graphs[stg]) < target_per_stage:
                    extracted_graphs[stg].append(pyg_data)
                    metadata_records.append(meta)
            if completed % 50 == 0 or completed == len(tasks):
                total_got = sum(len(v) for v in extracted_graphs.values())
                print(f"Progress: [{completed}/{len(tasks)}] tasks finished | Graphs Extracted: {total_got}/500 ({total_got/500*100:.1f}%)")

    # Verify balance
    print("\n" + "="*65)
    print("FINAL BALANCED GRAPH TALLY BY STAGE:")
    print("="*65)
    for s in [0, 1, 2, 3, 4]:
        print(f"  Stage {s}: {len(extracted_graphs[s])} Graphs")
        
    # Split into 80% train (80 per stage = 400) and 20% test (20 per stage = 100)
    train_graphs = []
    test_graphs = []
    
    np.random.seed(42)
    for s in [0, 1, 2, 3, 4]:
        g_list = extracted_graphs[s]
        np.random.shuffle(g_list)
        train_graphs.extend(g_list[:80])
        test_graphs.extend(g_list[80:100])
        
    print("\n" + "="*65)
    print(f"Dataset Split Summary:")
    print(f"  Training Set: {len(train_graphs)} Graphs (80 per stage)")
    print(f"  Testing Set:  {len(test_graphs)} Graphs (20 per stage)")
    print("="*65)
    
    # Save datasets to disk
    os.makedirs("dataset", exist_ok=True)
    train_path = "dataset/retinal_graphs_train.pt"
    test_path = "dataset/retinal_graphs_test.pt"
    summary_path = "dataset/retinal_graphs_summary.csv"
    
    torch.save(train_graphs, train_path)
    torch.save(test_graphs, test_path)
    pd.DataFrame(metadata_records).to_csv(summary_path, index=False)
    
    elapsed = time.time() - t_start
    print(f"\n✓ Saved Training Dataset to: {train_path} ({os.path.getsize(train_path)/1024/1024:.2f} MB)")
    print(f"✓ Saved Testing Dataset to:  {test_path} ({os.path.getsize(test_path)/1024/1024:.2f} MB)")
    print(f"✓ Saved Metadata Summary to: {summary_path}")
    print(f"✓ Total Execution Time:     {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")

if __name__ == "__main__":
    build_balanced_dataset()
