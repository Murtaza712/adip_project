"""
VasculoGNN - Massive Parallel Test Cohort Audit & Miss Analysis
Brute-forces the entire held-out test cohort (741 unseen images from test_dr_5stage.csv)
across 12 CPU cores against hospital ophthalmologist ground truth.

Computes:
1. 5-Stage Exact Match Accuracy
2. Adjacent-Stage (±1) Clinical Tolerance Accuracy
3. Binary Screening Accuracy (Normal vs Referable Disease)
4. Comprehensive Miss Breakdown: Exactly which stages miss and where they go
5. Exports:
   - 00_Baseline_VasculoGNN/results/test_audit_results.csv (Every single patient scan result)
   - 00_Baseline_VasculoGNN/results/test_audit_confusion_matrix.png (High-resolution confusion matrix heatmap)
"""

import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
import concurrent.futures

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.data import Data
import scipy.ndimage as ndi
from skimage.morphology import disk, skeletonize, white_tophat, black_tophat
from skimage.filters import frangi

class SizeInvariantReadout(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
    def forward(self, x, batch):
        mean_p = global_mean_pool(x, batch)
        num_graphs = int(batch.max().item()) + 1
        q90_list = []
        for i in range(num_graphs):
            nodes = x[batch == i]
            if nodes.size(0) > 1:
                q90_list.append(torch.quantile(nodes, 0.90, dim=0))
            else:
                q90_list.append(nodes.squeeze(0))
        q90_p = torch.stack(q90_list, dim=0)
        return self.proj(torch.cat([mean_p, q90_p], dim=-1))

class VasculoGATv2(nn.Module):
    def __init__(self, in_channels=6, edge_dim=3, hidden_dim=32, global_dim=7, num_classes=5, heads=4, dropout=0.25):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_dim, heads=heads, edge_dim=edge_dim, concat=True)
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=edge_dim, concat=False)
        self.dropout = nn.Dropout(dropout)
        self.readout = SizeInvariantReadout(hidden_dim)
        
        self.biomarker_mlp = nn.Sequential(
            nn.BatchNorm1d(global_dim),
            nn.Linear(global_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU()
        )
        self.gate = nn.Linear(64, 32)
        self.classifier = nn.Sequential(
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x, edge_index, edge_attr, global_biomarkers, batch):
        x = F.gelu(self.conv1(x, edge_index, edge_attr=edge_attr))
        x = self.dropout(x)
        x = F.gelu(self.conv2(x, edge_index, edge_attr=edge_attr))
        
        e_graph = self.readout(x, batch)
        if global_biomarkers.dim() == 1:
            global_biomarkers = global_biomarkers.unsqueeze(0)
        elif global_biomarkers.dim() == 3:
            global_biomarkers = global_biomarkers.squeeze(1)
        e_phys = self.biomarker_mlp(global_biomarkers)
        
        g = torch.sigmoid(self.gate(torch.cat([e_graph, e_phys], dim=-1)))
        h_fused = g * e_graph + (1.0 - g) * e_phys
        return self.classifier(h_fused)
worker_mc = None
worker_bin = None

def init_worker():
    global worker_mc, worker_bin
    torch.set_num_threads(1)
    worker_mc = VasculoGATv2(in_channels=6, num_classes=5, hidden_dim=32, heads=4)
    worker_mc.load_state_dict(torch.load("dataset/vasculogat_multiclass.pth", map_location="cpu", weights_only=True))
    worker_mc.eval()
    
    worker_bin = VasculoGATv2(in_channels=6, num_classes=2, hidden_dim=32, heads=4)
    worker_bin.load_state_dict(torch.load("dataset/vasculogat_binary.pth", map_location="cpu", weights_only=True))
    worker_bin.eval()

def extract_and_predict_single(task_tuple):
    filepath, true_stage, filename, doctor_note = task_tuple
    img = cv2.imread(filepath)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = 1024.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    green = img_resized[:, :, 1]
    
    fov = (gray > 18).astype(np.uint8)
    fov = cv2.erode(fov, disk(8))
    fov_area = int(fov.sum())
    if fov_area < 5000:
        return None
        
    # Phase 1: CLAHE (beta=2.0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    
    # Phase 2: Frangi Hessian
    inv = (255 - clahe).astype(np.float32) / 255.0
    vesselness = frangi(inv, sigmas=np.arange(1.0, 3.6, 0.8), black_ridges=False) * fov
    th = np.percentile(vesselness[fov > 0], 94.0)
    bin_v = (vesselness > th).astype(np.uint8)
    
    n_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_v)
    clean = np.zeros_like(bin_v)
    for l in range(1, n_lbls):
        if stats[l, cv2.CC_STAT_AREA] >= 25:
            clean[lbls == l] = 1
            
    skel = skeletonize(clean > 0, method="zhang").astype(np.uint8)
    skel_pts = np.argwhere(skel > 0)
    if len(skel_pts) < 100:
        return None
        
    vd = (clean.sum() / fov_area) * 100.0
    vld = skel.sum() / fov_area
    edt = ndi.distance_transform_edt(clean)
    
    # Lesion Detection (Microaneurysms + Hard Exudates)
    red = img_resized[:, :, 2]
    blue = img_resized[:, :, 0]
    v_dil = cv2.dilate(clean, disk(3))
    green_smooth = cv2.GaussianBlur(green, (5, 5), 1.0)
    b_top = black_tophat(green_smooth, disk(6)) * fov * (1 - v_dil)
    ma_bin = (b_top > 25).astype(np.uint8)
    n_ma, _, stats_ma, _ = cv2.connectedComponentsWithStats(ma_bin)
    num_ma = sum(1 for i in range(1, n_ma) if 3 <= stats_ma[i, cv2.CC_STAT_AREA] <= 50)
    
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
    
    # Crossing Number Node Extraction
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
    
    # Enrich node features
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
    batch_t = torch.zeros(N, dtype=torch.long)
    
    tortuosities = [d["tortuosity"] for _, _, d in G.edges(data=True)]
    mean_tau = float(np.mean(tortuosities)) if tortuosities else 1.0
    max_tau = float(np.max(tortuosities)) if tortuosities else 1.0
    global_biomarkers = torch.tensor([
        vd / 10.0,
        vld * 50.0,
        1.40,
        min(num_ma, 200) / 50.0,
        min(num_ex, 300) / 50.0,
        mean_tau,
        min(max_tau, 20.0) / 5.0
    ], dtype=torch.float).unsqueeze(0)
    
    with torch.no_grad():
        logits_mc = worker_mc(x_enriched, e_i, e_a, global_biomarkers, batch_t)
        probs_mc = F.softmax(logits_mc, dim=-1).squeeze().numpy()
        pred_mc = int(probs_mc.argmax())
        conf_mc = float(probs_mc[pred_mc])
        
        logits_bin = worker_bin(x_enriched, e_i, e_a, global_biomarkers, batch_t)
        probs_bin = F.softmax(logits_bin, dim=-1).squeeze().numpy()
        pred_bin = int(probs_bin.argmax())
    true_bin = 0 if true_stage == 0 else 1
    is_exact = (pred_mc == true_stage)
    is_adjacent = (abs(pred_mc - true_stage) <= 1)
    stage_diff = pred_mc - true_stage
    
    return {
        "filename": filename,
        "true_stage": true_stage,
        "doctor_notes": doctor_note,
        "pred_stage": pred_mc,
        "confidence": round(conf_mc * 100.0, 1),
        "is_exact": is_exact,
        "is_adjacent": is_adjacent,
        "stage_diff": stage_diff,
        "true_binary": true_bin,
        "pred_binary": pred_bin,
        "bin_correct": (true_bin == pred_bin),
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "VD": round(vd, 2),
        "VLD": round(vld, 4),
        "mean_tau": round(mean_tau, 4),
        "max_tau": round(max_tau, 4)
    }
def main():
    t_start = time.time()
    test_csv = "dataset/test_dr_5stage.csv"
    odir_csv = "dataset/full_df.csv"
    
    if not os.path.exists(test_csv):
        print(f"Error: Missing {test_csv}")
        return
        
    df_test = pd.read_csv(test_csv)
    df_odir = pd.read_csv(odir_csv) if os.path.exists(odir_csv) else None
    
    tasks = []
    for _, r in df_test.iterrows():
        fname = r["filename"]
        fpath = r["filepath"]
        stg = int(r["stage"])
        note = ""
        if df_odir is not None:
            match = df_odir[df_odir["filename"] == fname]
            if len(match) > 0:
                col = "Left-Diagnostic Keywords" if "_left" in fname else "Right-Diagnostic Keywords"
                note = str(match.iloc[0][col])
        tasks.append((fpath, stg, fname, note))
        
    print(f"\n[VasculoGNN Held-Out Test Audit: {len(tasks)} Scans across 12 CPU Cores]")
    
    # 1. Parallel Graph Extraction & Neural Inference across 12 CPU cores
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=12, initializer=init_worker) as executor:
        futures = {executor.submit(extract_and_predict_single, t): t for t in tasks}
        completed = 0
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            completed += 1
            if res is not None:
                results.append(res)
            if completed % 100 == 0 or completed == len(tasks):
                print(f"Audit Progress: [{completed}/{len(tasks)}] finished | Evaluated: {len(results)} scans")
                
    print(f"\n[OK] Completed full audit on {len(results)}/{len(tasks)} images in {time.time() - t_start:.2f}s.")
    df_res = pd.DataFrame(results)
    
    # 4. Compute Comprehensive Accuracy Telemetry
    total_samples = len(df_res)
    exact_count = int(df_res["is_exact"].sum())
    exact_acc = (exact_count / total_samples) * 100.0
    
    adj_count = int(df_res["is_adjacent"].sum())
    adj_acc = (adj_count / total_samples) * 100.0
    
    bin_count = int(df_res["bin_correct"].sum())
    bin_acc = (bin_count / total_samples) * 100.0
    
    print(f"\nOverall Accuracy Telemetry (N = {total_samples} Held-Out Scans):")
    print(f"  1. Binary Screening Accuracy (Normal vs Disease): {bin_acc:.2f}% ({bin_count}/{total_samples})")
    print(f"  2. Clinical Adjacent Accuracy (±1 Stage Tolerant): {adj_acc:.2f}% ({adj_count}/{total_samples})")
    print(f"  3. Exact 5-Stage Multi-Class Accuracy:            {exact_acc:.2f}% ({exact_count}/{total_samples})")
    print(f"     (Random Guessing Baseline on 5 classes = 20.00%)")
    
    # 5. Per-Stage Sensitivity Breakdown
    stage_names = ["Stage 0 (Normal)", "Stage 1 (Mild NPDR)", "Stage 2 (Moderate NPDR)", "Stage 3 (Severe NPDR)", "Stage 4 (Proliferative DR)"]
    per_stage_rows = []
    for s in range(5):
        sub = df_res[df_res["true_stage"] == s]
        if len(sub) > 0:
            s_exact = int(sub["is_exact"].sum())
            s_adj = int(sub["is_adjacent"].sum())
            per_stage_rows.append({
                "Stage": s,
                "Clinical Diagnosis": stage_names[s],
                "Total Scans": len(sub),
                "Exact Matches": s_exact,
                "Exact Accuracy": f"{(s_exact/len(sub))*100:.1f}%",
                "Adjacent (±1) Matches": s_adj,
                "Adjacent Accuracy": f"{(s_adj/len(sub))*100:.1f}%"
            })
    df_stage_perf = pd.DataFrame(per_stage_rows)
    print("\nPER-STAGE DIAGNOSTIC PERFORMANCE:")
    print(df_stage_perf.to_string(index=False))
    
    # 6. Detailed Miss Breakdown (Where did the model miss?)
    print("\nDetailed Miss Analysis (Error Cross-Talk):")
    misses = df_res[~df_res["is_exact"]]
    print(f"Total Misses: {len(misses)} / {total_samples} ({len(misses)/total_samples*100:.1f}%)")
    print(f"  - Borderline Adjacent Misses (Off by ±1 Stage): {len(misses[misses['is_adjacent']])} ({len(misses[misses['is_adjacent']])/len(misses)*100:.1f}% of all misses!)")
    print(f"  - Major Errors (Off by ≥ 2 Stages):             {len(misses[~misses['is_adjacent']])} ({len(misses[~misses['is_adjacent']])/len(misses)*100:.1f}% of all misses)")
    
    print("\nTOP 10 MISCLASSIFICATION CROSS-TALK PATTERNS:")
    cross_talk = misses.groupby(["true_stage", "pred_stage"]).size().reset_index(name="count")
    cross_talk["true_name"] = cross_talk["true_stage"].map(lambda x: stage_names[x])
    cross_talk["pred_name"] = cross_talk["pred_stage"].map(lambda x: stage_names[x])
    cross_talk = cross_talk.sort_values(by="count", ascending=False).head(10)
    for _, row in cross_talk.iterrows():
        diff = row["pred_stage"] - row["true_stage"]
        kind = "Adjacent Borderline" if abs(diff) == 1 else "Major Miss"
        print(f"  True {row['true_name']} -> Predicted as {row['pred_name']}: {row['count']:3d} scans ({kind})")
        
    # 7. Save Complete Audit Results CSV
    results_dir = os.path.join("00_Baseline_VasculoGNN", "results")
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, "test_audit_results.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[OK] Saved detailed per-scan diagnostic audit to: {out_csv}")
    
    # 8. Render and Save Confusion Matrix Heatmap
    cm = confusion_matrix(df_res["true_stage"], df_res["pred_stage"], labels=[0, 1, 2, 3, 4])
    plt.figure(figsize=(9, 7.5))
    short_labels = ["Stage 0\nNormal", "Stage 1\nMild", "Stage 2\nModerate", "Stage 3\nSevere", "Stage 4\nPDR"]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=short_labels, yticklabels=short_labels)
    plt.title(f"VasculoGNN Complete Held-Out Test Audit (N = {total_samples})\nExact Accuracy: {exact_acc:.1f}% | Adjacent (±1) Accuracy: {adj_acc:.1f}%", fontsize=11, fontweight='bold')
    plt.xlabel("Predicted DR Stage", fontsize=10, fontweight='bold')
    plt.ylabel("Doctor Ground Truth (Hospital Verified)", fontsize=10, fontweight='bold')
    plt.tight_layout()
    cm_path = os.path.join(results_dir, "test_audit_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[OK] Saved high-resolution confusion matrix heatmap to: {cm_path}")
    print(f"[OK] Full Audit Completed in {time.time() - t_start:.2f} seconds.")

if __name__ == "__main__":
    main()
