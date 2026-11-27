"""
VasculoGNN - Single Image Interactive Clinical Diagnostic Inspector
Inspects the complete pipeline on a retinal fundus image:
1. Optical Restoration & Contrast Enhancement
2. Vessel Segmentation & 1-Pixel Skeleton
3. Anatomical Graph Construction (Bifurcations, Tips, Tortuosity)
4. GATv2 Neural Diagnosis (Binary Screening + 5-Stage Severity)
5. Glass-Box Attention Heatmap (Highlights diseased branches)

Usage:
  .venv/bin/python 00_Baseline_VasculoGNN/scripts/predict_single_image.py --image <path_or_filename>
"""

import os
import sys
import argparse
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import scipy.ndimage as ndi
from skimage.morphology import disk, skeletonize
from skimage.filters import frangi

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.data import Data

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
        
    def forward(self, x, edge_index, edge_attr, global_biomarkers, batch, return_attention=False):
        if return_attention:
            x, (edge_index_1, alpha_1) = self.conv1(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
        else:
            x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = F.gelu(x)
        x = self.dropout(x)
        
        if return_attention:
            x, (edge_index_2, alpha_2) = self.conv2(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
        else:
            x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = F.gelu(x)
        
        e_graph = self.readout(x, batch)
        if global_biomarkers.dim() == 1:
            global_biomarkers = global_biomarkers.unsqueeze(0)
        elif global_biomarkers.dim() == 3:
            global_biomarkers = global_biomarkers.squeeze(1)
        e_phys = self.biomarker_mlp(global_biomarkers)
        
        g = torch.sigmoid(self.gate(torch.cat([e_graph, e_phys], dim=-1)))
        h_fused = g * e_graph + (1.0 - g) * e_phys
        logits = self.classifier(h_fused)
        
        if return_attention:
            return logits, edge_index_2, alpha_2
        return logits
def run_diagnostic_inspection(image_input: str, save_fig_path: str = None):
    # 1. Resolve Path
    if os.path.exists(image_input):
        resolved_path = image_input
    elif os.path.exists(os.path.join("dataset/ODIR-5K/ODIR-5K/Training Images", image_input)):
        resolved_path = os.path.join("dataset/ODIR-5K/ODIR-5K/Training Images", image_input)
    elif os.path.exists(os.path.join("dataset/ODIR-5K/ODIR-5K/Testing Images", image_input)):
        resolved_path = os.path.join("dataset/ODIR-5K/ODIR-5K/Testing Images", image_input)
    else:
        print(f"Error: Could not locate image '{image_input}'")
        return
    print(f"\n[VasculoGNN Diagnostic Inspection: {os.path.basename(resolved_path)}]")
    
    t0 = time.time()
    img_bgr = cv2.imread(resolved_path)
    if img_bgr is None:
        print(f"Error: Failed to read image from {resolved_path}")
        return
        
    orig_h, orig_w = img_bgr.shape[:2]
    print(f"[Step 1/5] Loaded Input Photograph: {orig_w}x{orig_h} px")
    
    # Resize to standard analysis resolution
    scale = 1024.0 / max(orig_h, orig_w)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    img_resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    green = img_resized[:, :, 1]
    fov = cv2.erode((gray > 18).astype(np.uint8), disk(8))
    fov_pixels = int(fov.sum())
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    green = img_resized[:, :, 1]
    red = img_resized[:, :, 2]
    blue = img_resized[:, :, 0]
    fov = cv2.erode((gray > 18).astype(np.uint8), disk(8))
    fov_pixels = int(fov.sum())
    
    # Optical Restoration
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    print(f"[Step 2/5] Optical Restoration: Green Channel isolated, CLAHE (beta=2.0) applied.")
    
    # Multiscale Frangi Ridge Segmentation
    inv = (255 - clahe).astype(np.float32) / 255.0
    vesselness = frangi(inv, sigmas=np.arange(1.0, 3.6, 0.8), black_ridges=False) * fov
    th = np.percentile(vesselness[fov > 0], 94.0)
    bin_v = (vesselness > th).astype(np.uint8)
    
    n_lbls, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_v)
    clean_vessels = np.zeros_like(bin_v)
    for l in range(1, n_lbls):
        if stats[l, cv2.CC_STAT_AREA] >= 25:
            clean_vessels[lbls == l] = 1
            
    # Zhang-Suen Thinning
    skel = skeletonize(clean_vessels > 0, method="zhang").astype(np.uint8)
    vessel_area_density = (clean_vessels.sum() / fov_pixels) * 100.0
    vessel_length_density = skel.sum() / fov_pixels
    
    # Lesion Extraction
    v_dil = cv2.dilate(clean_vessels, disk(3))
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
    
    print(f"[Step 3/5] Segmentation Complete: VD = {vessel_area_density:.2f}% | MA Count = {num_ma} | EX Count = {num_ex}")
    # Crossing Number Parsing
    skel_pts = np.argwhere(skel > 0)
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
    
    # NetworkX Graph
    G = nx.Graph()
    node_pos = {}
    for i in range(1, num_nodes):
        pts = np.argwhere(node_labels == i)
        cy, cx = pts.mean(axis=0)
        G.add_node(i, x=cx, y=cy, ntype="tip" if cn_map[pts[:, 0], pts[:, 1]].max() == 1 else "bifurcation")
        node_pos[i] = (cx, cy)
        
    visited_edges = set()
    body_mask = (cn_map == 2).astype(np.uint8)
    edt = ndi.distance_transform_edt(clean_vessels)
    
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
    tortuosities = [d["tortuosity"] for _, _, d in G.edges(data=True)]
    mean_tau = np.mean(tortuosities) if tortuosities else 1.0
    max_tau = np.max(tortuosities) if tortuosities else 1.0
    
    print(f"[Step 4/5] Anatomical Graph Constructed: {G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges")
    print(f"           Mean Tortuosity (tau): {mean_tau:.4f} | Max Branch Tortuosity: {max_tau:.4f}")
    
    # PyG conversion & feature enrichment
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
        
    x_tensor = torch.tensor(x_feats, dtype=torch.float)
    edge_index_tensor = torch.tensor(e_idx, dtype=torch.long).t().contiguous()
    edge_attr_tensor = torch.tensor(e_attr, dtype=torch.float)
    
    # Enrich node features with incident edge attributes
    N = x_tensor.shape[0]
    edge_src = edge_index_tensor[0]
    tau = edge_attr_tensor[:, 1]
    cal = edge_attr_tensor[:, 2]
    
    tau_sum = torch.zeros(N).scatter_add_(0, edge_src, tau)
    cnt = torch.zeros(N).scatter_add_(0, edge_src, torch.ones_like(tau)).clamp(min=1)
    mean_node_tau = tau_sum / cnt
    
    cal_sum = torch.zeros(N).scatter_add_(0, edge_src, cal)
    mean_node_cal = cal_sum / cnt
    
    x_enriched = torch.cat([x_tensor, mean_node_tau.unsqueeze(1), mean_node_cal.unsqueeze(1)], dim=1)
    
    # Step 5: Neural GATv2 Forward Pass & Attention Extraction
    print(f"[Step 5/5] Running GATv2 Neural Inference & Extracting Attention Weights...")
    
    multiclass_weights = "dataset/vasculogat_multiclass.pth"
    binary_weights = "dataset/vasculogat_binary.pth"
    
    gat_model = VasculoGATv2(in_channels=6, num_classes=5, hidden_dim=32, heads=4)
    if os.path.exists(multiclass_weights):
        gat_model.load_state_dict(torch.load(multiclass_weights, map_location="cpu", weights_only=True))
        print(f"           Loaded trained specialist weights: {multiclass_weights}")
    gat_model.eval()
    
    binary_model = VasculoGATv2(in_channels=6, num_classes=2, hidden_dim=32, heads=4)
    if os.path.exists(binary_weights):
        binary_model.load_state_dict(torch.load(binary_weights, map_location="cpu", weights_only=True))
        print(f"           Loaded trained binary screening weights: {binary_weights}")
    binary_model.eval()
    
    global_biomarkers = torch.tensor([
        vessel_area_density / 10.0,
        vessel_length_density * 50.0,
        1.40,
        min(num_ma, 200) / 50.0,
        min(num_ex, 300) / 50.0,
        mean_tau,
        min(max_tau, 20.0) / 5.0
    ], dtype=torch.float).unsqueeze(0)
    
    batch_idx = torch.zeros(N, dtype=torch.long)
    with torch.no_grad():
        logits, attn_edge_idx, attn_weights = gat_model(x_enriched, edge_index_tensor, edge_attr_tensor, global_biomarkers, batch_idx, return_attention=True)
        probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()
        pred_stage = int(probs.argmax())
        
        bin_logits = binary_model(x_enriched, edge_index_tensor, edge_attr_tensor, global_biomarkers, batch_idx)
        bin_probs = F.softmax(bin_logits, dim=-1).squeeze().cpu().numpy()
        pred_bin = int(bin_probs.argmax())
        alpha_scalar = attn_weights.mean(dim=-1).cpu().numpy()
    alpha_norm = (alpha_scalar - alpha_scalar.min()) / (alpha_scalar.max() - alpha_scalar.min() + 1e-10)
    
    stage_names = [
        "Stage 0: Normal Control",
        "Stage 1: Mild NPDR",
        "Stage 2: Moderate NPDR",
        "Stage 3: Severe NPDR",
        "Stage 4: Proliferative DR"
    ]
    
    # Ground Truth Lookup from Curated Datasets
    gt_stage = None
    gt_notes = "Not in training/test metadata"
    base_filename = os.path.basename(resolved_path)
    
    for csv_candidate in ["dataset/train_dr_5stage.csv", "dataset/test_dr_5stage.csv"]:
        if os.path.exists(csv_candidate):
            df_check = pd.read_csv(csv_candidate)
            match = df_check[df_check["filename"] == base_filename]
            if len(match) > 0:
                gt_stage = int(match.iloc[0]["stage"])
                break
                
    if os.path.exists("dataset/full_df.csv"):
        df_full = pd.read_csv("dataset/full_df.csv")
        full_match = df_full[df_full["filename"] == base_filename]
        if len(full_match) > 0:
            col = "Left-Diagnostic Keywords" if "_left" in base_filename else "Right-Diagnostic Keywords"
            gt_notes = str(full_match.iloc[0][col])
            
    # Evaluation comparison
    if gt_stage is not None:
        is_exact = (pred_stage == gt_stage)
        is_adjacent = (abs(pred_stage - gt_stage) <= 1)
        if is_exact:
            eval_verdict = "[OK] EXACT MEDICAL MATCH (Model is 100% correct!)"
        elif is_adjacent:
            eval_verdict = f"~ ADJACENT STAGE MATCH (Clinically Acceptable: True={gt_stage}, Pred={pred_stage})"
        else:
            eval_verdict = f"[FAIL] MISCLASSIFICATION (True={gt_stage}, Pred={pred_stage})"
    else:
        eval_verdict = "Unlabeled Scan (New Test Image)"
        
    print("\nClinical Diagnostic Report Card & Ground Truth Verification:")
    if gt_stage is not None:
        print(f"  Doctor Ground Truth:      {stage_names[gt_stage]}")
        print(f"  Hospital Diagnosis Notes: \"{gt_notes}\"")
    print(f"  Neural GAT Prediction:    {stage_names[pred_stage]} (Confidence: {probs[pred_stage]*100:.1f}%)")
    print(f"  Verification Status:      {eval_verdict}")
    print(f"  Primary Triage Screening: {'[OK] Normal (No Action Needed)' if pred_stage == 0 else '[WARN] REFERABLE DISEASE (Refer to Ophthalmologist)'}")
    # Extract Top-3 Highest-Attention Pathological Branches
    inv_mapping = {new_id: old_id for old_id, new_id in mapping.items()}
    sorted_attn_indices = np.argsort(alpha_scalar)[::-1]
    seen_pairs = set()
    top_branches = []
    for a_idx in sorted_attn_indices:
        u_pyg = int(edge_index_np[0, a_idx])
        v_pyg = int(edge_index_np[1, a_idx])
        if u_pyg == v_pyg:
            continue
        pair = tuple(sorted((u_pyg, v_pyg)))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            u_orig = inv_mapping.get(u_pyg)
            v_orig = inv_mapping.get(v_pyg)
            if u_orig is not None and v_orig is not None and G.has_edge(u_orig, v_orig):
                e_data = G[u_orig][v_orig]
                b_tau = float(e_data.get("tortuosity", 1.0))
                b_cal = float(e_data.get("caliber", 1.0))
                b_len = float(e_data.get("length", 1.0))
                attn_w = float(alpha_scalar[a_idx])
                top_branches.append((u_pyg, v_pyg, attn_w, b_tau, b_cal, b_len))
                if len(top_branches) == 3:
                    break
    print(f"  Vessel Area Density (VD): {vessel_area_density:.2f}% (Healthy Ref: 4.0 - 8.0% | Ischemic Drop: < 3.2%)")
    print(f"  Microaneurysms Detected:  {num_ma} (Dark Lesions via Black Top-Hat)")
    print(f"  Hard Exudates Detected:   {num_ex} (Bright Lesions via White Top-Hat)")
    print(f"  Max Branch Tortuosity:    {max_tau:.4f} ({'Pathological Corkscrews Present' if max_tau > 3.0 else 'Normal Gentle Curves'})")
    for rank, (u_n, v_n, a_w, b_tau, b_cal, b_len) in enumerate(top_branches, 1):
        print(f"    #{rank}: Branch ({u_n} <-> {v_n}) | Attention: {a_w:.4f} | Tortuosity: {b_tau:.2f} | Caliber: {b_cal:.1f}px")
    print(f"  Analysis Latency:         {time.time() - t0:.2f} seconds on CPU\n")
    # 4-Panel Visualization
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    
    # Panel 1: Original
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"1. Input Fundus Photograph\n{os.path.basename(resolved_path)}", fontsize=11, fontweight='bold')
    axes[0].axis('off')
    
    # Panel 2: Segmented Vessels & Centerline
    axes[1].imshow(clean_vessels, cmap='Blues')
    axes[1].imshow(np.ma.masked_where(skel == 0, skel), cmap='autumn', alpha=0.9)
    axes[1].set_title(f"2. Microvascular Segmentation\nVD: {vessel_area_density:.2f}% | VLD: {vessel_length_density:.4f}", fontsize=11)
    axes[1].axis('off')
    
    # Panel 3: Topological Graph Nodes
    axes[2].imshow(clahe, cmap='gray')
    tip_pts = [node_pos[n] for n in G.nodes() if G.nodes[n]["ntype"] == "tip"]
    junc_pts = [node_pos[n] for n in G.nodes() if G.nodes[n]["ntype"] == "bifurcation"]
    if tip_pts:
        tx, ty = zip(*tip_pts)
        axes[2].scatter(tx, ty, c='cyan', s=12, label='Capillary Tip (Cn=1)', zorder=4)
    if junc_pts:
        jx, jy = zip(*junc_pts)
        axes[2].scatter(jx, jy, c='red', s=18, label='Bifurcation (Cn>=3)', zorder=5)
    axes[2].set_title(f"3. Anatomical Graph G=(V,E)\n{G.number_of_nodes()} Nodes | {G.number_of_edges()} Edges", fontsize=11)
    axes[2].legend(loc='lower left', fontsize=9, framealpha=0.8)
    axes[2].axis('off')
    
    # Panel 4: Glass-Box Attention Heatmap Overlay
    axes[3].imshow(img_rgb, alpha=0.7)
    node_coords = np.array([node_pos[n] for n in sorted(G.nodes())])
    cmap = plt.cm.inferno
    for e in range(edge_index_np.shape[1]):
        u = edge_index_np[0, e]
        v = edge_index_np[1, e]
        a = alpha_norm[e]
        color = cmap(a)
        lw = 1.0 + 3.0 * a
        axes[3].plot([node_coords[u, 0], node_coords[v, 0]], [node_coords[u, 1], node_coords[v, 1]], color=color, linewidth=lw, alpha=0.85)
        
    axes[3].scatter(node_coords[:, 0], node_coords[:, 1], c='white', s=6, edgecolors='black', linewidths=0.3, zorder=5)
    axes[3].set_title(f"4. GATv2 Attention Heatmap (α_uv)\nPredicted: {stage_names[pred_stage]}", fontsize=11, color='green', fontweight='bold')
    axes[3].axis('off')
    
    plt.tight_layout()
    out_file = save_fig_path or f"diagnostic_result_{os.path.basename(resolved_path).split('.')[0]}.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"\n[OK] Saved high-resolution 4-panel diagnostic visualization to: {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VasculoGNN Single Image Diagnostic Inspector")
    parser.add_argument("--image", type=str, required=True, help="Filename or full path to fundus image")
    parser.add_argument("--save", type=str, default=None, help="Output plot filename")
    args = parser.parse_args()
    
    run_diagnostic_inspection(args.image, args.save)
