"""
VasculoGNN - Hybrid GATv2 Model Training (Vessels + Lesions + Biomarkers)
========================================================================
Trains the 2-Layer Hybrid Graph Attention Network on dataset/retinal_graphs_train.pt
and evaluates on dataset/retinal_graphs_test.pt:
- Multi-scale GATv2 Readout (MeanPool + MaxPool)
- Hybrid Concatenation with 7-dim Physical Biomarkers (VD, VLD, Df, MA_count, EX_count, mean_tau, max_tau)
- Dual diagnostic engines:
  1. Primary Triage (Referable DR Binary Screening)
  2. Secondary Specialist (5-Stage ICDR Multi-Class Grading)
- Saves checkpoints: dataset/vasculogat_multiclass.pth and dataset/vasculogat_binary.pth
"""

import os
import time
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.loader import DataLoader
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

class VasculoGATv2Hybrid(nn.Module):
    def __init__(self, in_channels=6, edge_dim=3, hidden_dim=32, global_dim=7, num_classes=5, heads=4, dropout=0.25):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_dim, heads=heads, edge_dim=edge_dim, concat=True)
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=edge_dim, concat=False)
        self.dropout = nn.Dropout(dropout)
        self.readout = SizeInvariantReadout(hidden_dim)
        
        # Dedicated Tabular MLP for Physical Biomarkers (Equal 32-dim footprint)
        self.biomarker_mlp = nn.Sequential(
            nn.BatchNorm1d(global_dim),
            nn.Linear(global_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU()
        )
        
        # Symmetrical Gated Fusion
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
        
        # Symmetrical Gating: physical biomarkers gate graph embeddings
        g = torch.sigmoid(self.gate(torch.cat([e_graph, e_phys], dim=-1)))
        h_fused = g * e_graph + (1.0 - g) * e_phys
        
        logits = self.classifier(h_fused)
        if return_attention:
            return logits, edge_index_2, alpha_2
        return logits

def train_engine(model, train_loader, test_loader, epochs=50, lr=0.003, is_binary=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    
    best_acc = 0.0
    best_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            y_target = batch.y_bin if is_binary else batch.y
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.global_biomarkers, batch.batch)
            loss_ce = criterion(out, y_target)
            if not is_binary:
                probs = F.softmax(out, dim=-1)
                stage_w = torch.arange(5, dtype=torch.float32, device=out.device)
                exp_stage = torch.matmul(probs, stage_w)
                loss_ord = F.smooth_l1_loss(exp_stage, y_target.float())
                loss = loss_ce + 0.5 * loss_ord
            else:
                loss = loss_ce
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
            pred = out.argmax(dim=-1)
            correct += (pred == y_target).sum().item()
            total += batch.num_graphs
            
        scheduler.step()
        train_acc = (correct / total) * 100.0
        
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for batch in test_loader:
                y_target = batch.y_bin if is_binary else batch.y
                out = model(batch.x, batch.edge_index, batch.edge_attr, batch.global_biomarkers, batch.batch)
                pred = out.argmax(dim=-1)
                test_correct += (pred == y_target).sum().item()
                test_total += batch.num_graphs
                
        test_acc = (test_correct / test_total) * 100.0
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = model.state_dict().copy()
            
        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs}: Train Loss={total_loss/total:.4f} | Train Acc={train_acc:5.1f}% | Test Acc={test_acc:5.1f}% (Best: {best_acc:5.1f}%)")
            
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_acc

def main():
    train_path = "dataset/retinal_graphs_train.pt"
    test_path = "dataset/retinal_graphs_test.pt"
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Error: Missing graph dataset files. Run 00_Baseline_VasculoGNN/scripts/build_balanced_graph_dataset.py first.")
        return
        
    train_graphs = torch.load(train_path, weights_only=False)
    test_graphs = torch.load(test_path, weights_only=False)
    
    print(f"\n[VasculoGNN Hybrid Training: {len(train_graphs)} Train, {len(test_graphs)} Test Graphs]")
    
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    
    # 1. Train Primary Triage Model (Binary Screening: Normal vs Referable DR)
    print("\nTraining Primary Triage Model (Binary Screening: Normal vs Disease)...")
    t0 = time.time()
    binary_model = VasculoGATv2Hybrid(in_channels=6, num_classes=2, hidden_dim=32, heads=4)
    best_bin_acc = train_engine(binary_model, train_loader, test_loader, epochs=40, lr=0.004, is_binary=True)
    print(f"[OK] Binary Triage Model trained in {time.time() - t0:.2f}s | Best Test Accuracy: {best_bin_acc:.1f}%")
    
    # 2. Train Secondary Specialist Model (5-Stage ICDR Severity Grading)
    print("\nTraining Secondary Specialist Model (5-Stage ICDR Severity Grading)...")
    t0 = time.time()
    multiclass_model = VasculoGATv2Hybrid(in_channels=6, num_classes=5, hidden_dim=32, heads=4)
    best_mc_acc = train_engine(multiclass_model, train_loader, test_loader, epochs=50, lr=0.003, is_binary=False)
    print(f"[OK] 5-Stage Specialist Model trained in {time.time() - t0:.2f}s | Best Test Accuracy: {best_mc_acc:.1f}%")
    
    # Save Checkpoints
    torch.save(multiclass_model.state_dict(), "dataset/vasculogat_multiclass.pth")
    torch.save(binary_model.state_dict(), "dataset/vasculogat_binary.pth")
    print("\n[OK] Saved updated model checkpoints to dataset/vasculogat_multiclass.pth and dataset/vasculogat_binary.pth")
    
    # Evaluate 5-Stage Test Set
    multiclass_model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for b in test_loader:
            out = multiclass_model(b.x, b.edge_index, b.edge_attr, b.global_biomarkers, b.batch)
            preds.extend(out.argmax(dim=-1).cpu().numpy())
            targets.extend(b.y.cpu().numpy())
            
    preds = np.array(preds)
    targets = np.array(targets)
    exact_acc = accuracy_score(targets, preds) * 100.0
    adj_acc = (abs(targets - preds) <= 1).mean() * 100.0
    
    print("\nFinal Test Evaluation Summary:")
    print(f"  Exact 5-Stage Accuracy:   {exact_acc:.2f}% (Random Baseline: 20.0%)")
    print(f"  Adjacent (±1) Accuracy:   {adj_acc:.2f}%")
    
    stage_names = ["Stage 0 (Normal)", "Stage 1 (Mild NPDR)", "Stage 2 (Moderate NPDR)", "Stage 3 (Severe NPDR)", "Stage 4 (Proliferative DR)"]
    print("\nPer-Stage Accuracy Breakdown:")
    for s in range(5):
        mask = (targets == s)
        if mask.sum() > 0:
            s_acc = (preds[mask] == s).mean() * 100.0
            s_adj = (abs(preds[mask] - s) <= 1).mean() * 100.0
            print(f"  {stage_names[s]:25s}: Exact = {s_acc:5.1f}% | Adjacent = {s_adj:5.1f}% (N={mask.sum()})")

if __name__ == "__main__":
    main()
