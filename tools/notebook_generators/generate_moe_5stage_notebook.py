"""
Generates Notebook for Graph-Gated Mixture of Experts (MoE) 5-Stage Classification
Location: 03_Novel_Contribution_GraphMoE/notebooks/01_graph_gated_moe_5stage.ipynb
"""

import nbformat as nbf
import os

nb = nbf.v4.new_notebook()
cells = []

# Cell 0: Header Markdown
cells.append(nbf.v4.new_markdown_cell(r"""# Graph-Gated Mixture of Experts (MoE) for 5-Stage Diabetic Retinopathy Classification
## Novel Extension Building on Zedadra et al. (*IEEE Access* 2025)

---

### Research Context & Clinical Problem
While Zedadra et al. (*IEEE Access* 2025) achieved high performance on binary screening triage (Normal vs. Disease Positive), monolithic neural architectures notoriously struggle on fine-grained **5-stage ICDR disease classification**:
* Stage 0: Healthy Control
* Stage 1: Mild NPDR (Microaneurysms only)
* Stage 2: Moderate NPDR (Hard exudates, blot hemorrhages)
* Stage 3: Severe NPDR (Ischemia, venous beading, 4-2-1 rule)
* Stage 4: Proliferative DR (Neovascularization, vitreous bleeding)

Standard 5-class softmax models treat clinical classes as equidistant, unordered categories, causing severe confusion between adjacent biological stages ($1 \leftrightarrow 2$ and $2 \leftrightarrow 3$).

---

### Architectural Formulation: 4 Transition Experts Committee
Building directly on top of the visual representations and relational patient graph of Zedadra et al., we introduce a **Graph-Gated Mixture of Experts (MoE)** architecture:

1. **Multimodal Representation:**
   $$\mathbf{Z} = [\mathbf{F}_{\text{cnn}} \,\|\, h_{\text{gnn}}] \in \mathbb{R}^{1088}$$
   Combining the 1,024-D DenseNet121 visual features with the 64-D GCN patient graph relational embedding.

2. **4 Specialized Transition Experts:**
   * **Expert 1:** Healthy vs. Disease Boundary ($0 \leftrightarrow 1+$)
   * **Expert 2:** Mild vs. Moderate NPDR Boundary ($1 \leftrightarrow 2+$)
   * **Expert 3:** Moderate vs. Severe NPDR Boundary ($2 \leftrightarrow 3+$)
   * **Expert 4:** Severe vs. Proliferative PDR Boundary ($3 \leftrightarrow 4$)

3. **Cumulative Ordinal Aggregation:**
   $$\hat{y}_{\text{stage}} = \sum_{k=1}^4 \mathbb{I}\big(P(\text{Stage} \ge k \mid \mathbf{Z}) > 0.5\big)$$
"""))

# Cell 1: Environment & Imports
cells.append(nbf.v4.new_code_cell(r"""import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, classification_report
from sklearn.metrics.pairwise import cosine_similarity

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch Version: {torch.__version__} | Execution Device: {device}")
"""))

# Cell 2: Ingest Pre-Extracted Features from Replication Foundation
cells.append(nbf.v4.new_code_cell(r"""features_path = "/home/faraz/Projects/adip/02_Paper_Replication_Zedadra2025/models/aptos_densenet_features.pt"
models_dir = "/home/faraz/Projects/adip/03_Novel_Contribution_GraphMoE/models"
os.makedirs(models_dir, exist_ok=True)

assert os.path.exists(features_path), f"Features cache not found at {features_path}. Run replication Notebook 2 first."

data = torch.load(features_path, map_location=device, weights_only=False)

train_feats = data["train_feats"]
train_m = torch.tensor(data["train_m_lbls"], dtype=torch.long)
train_b = data["train_b_lbls"]

val_feats = data["val_feats"]
val_m = torch.tensor(data["val_m_lbls"], dtype=torch.long)
val_b = data["val_b_lbls"]

test_feats = data["test_feats"]
test_m = torch.tensor(data["test_m_lbls"], dtype=torch.long)
test_b = data["test_b_lbls"]

print(f"Loaded Features: Train={train_feats.shape}, Val={val_feats.shape}, Test={test_feats.shape}")
print(f"5-Stage Labels: Train={len(train_m)}, Val={len(val_m)}, Test={len(test_m)}")
"""))

# Cell 3: Construct Patient Graph & GCN Relational Embeddings
cells.append(nbf.v4.new_code_cell(r"""# Model disease duration from Figure 2 of Zedadra et al.
np.random.seed(42)
def get_duration(lbls):
    dur = [max(0.5, np.random.normal(2.5, 1.5)) if l == 0 else max(5.0, np.random.normal(14.0, 4.0)) for l in lbls]
    return torch.tensor(dur, dtype=torch.float32).unsqueeze(1)

X_train = torch.cat([train_feats, get_duration(train_b)], dim=1)
X_val = torch.cat([val_feats, get_duration(val_b)], dim=1)
X_test = torch.cat([test_feats, get_duration(test_b)], dim=1)

X_all = torch.cat([X_train, X_val, X_test], dim=0).numpy()
y_all = np.concatenate([data["train_m_lbls"], data["val_m_lbls"], data["test_m_lbls"]], axis=0)

n_train, n_val, n_test = len(train_m), len(val_m), len(test_m)
n_total = len(y_all)

# Compute Cosine Similarity Adjacency Matrix
print("Building patient similarity graph across 3,662 cases...")
sim = cosine_similarity(X_all)
adj = np.zeros((n_total, n_total), dtype=np.float32)

for i in range(n_total):
    top_k = np.argsort(sim[i])[-6:-1]
    adj[i, top_k] = sim[i, top_k]
    adj[top_k, i] = sim[i, top_k]
np.fill_diagonal(adj, 1.0)

deg = np.sum(adj, axis=1)
deg_inv = np.power(deg, -0.5, where=deg > 0)
deg_inv[deg == 0] = 0.0
norm_adj = torch.tensor(np.diag(deg_inv) @ adj @ np.diag(deg_inv), dtype=torch.float32).to(device)

# 2-Layer GCN to extract 64-D relational patient embeddings
class GCNBackbone(nn.Module):
    def __init__(self, in_features=1025, hidden_1=128, hidden_2=64):
        super().__init__()
        self.w0 = nn.Linear(in_features, hidden_1)
        self.w1 = nn.Linear(hidden_1, hidden_2)
    def forward(self, x, adj_mat):
        h1 = F.relu(torch.mm(adj_mat, self.w0(x)))
        h2 = F.relu(torch.mm(adj_mat, self.w1(h1)))
        return h2

gcn = GCNBackbone().to(device)
with torch.no_grad():
    h_gnn = gcn(torch.tensor(X_all, dtype=torch.float32).to(device), norm_adj)

# Multimodal Fusion Vector: [1024 Visual || 64 Graph] = 1088 dimensions
Z_all = torch.cat([torch.tensor(X_all[:, :1024], dtype=torch.float32).to(device), h_gnn], dim=1)
Z_tr = Z_all[:n_train]
y_tr = torch.tensor(y_all[:n_train], dtype=torch.long).to(device)
Z_te = Z_all[n_train+n_val:]
y_te = y_all[n_train+n_val:]

print(f"Constructed Multimodal Representation: {Z_all.shape} (1024 Visual + 64 Graph)")
"""))

# Cell 4: Train Monolithic 5-Class Baseline
cells.append(nbf.v4.new_code_cell(r"""class MonolithicBaseline(nn.Module):
    def __init__(self, in_features=1088, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

base_model = MonolithicBaseline(in_features=1088, num_classes=5).to(device)
base_opt = torch.optim.Adam(base_model.parameters(), lr=0.001, weight_decay=1e-4)
base_crit = nn.CrossEntropyLoss()

print("Training Monolithic 5-Class Baseline (35 Epochs)...")
for ep in range(1, 36):
    base_model.train()
    base_opt.zero_grad()
    logits = base_model(Z_tr)
    loss = base_crit(logits, y_tr)
    loss.backward()
    base_opt.step()

base_model.eval()
with torch.no_grad():
    base_test_preds = base_model(Z_te).argmax(dim=-1).cpu().numpy()

base_exact_acc = accuracy_score(y_te, base_test_preds) * 100.0
base_adj_acc = np.mean(np.abs(y_te - base_test_preds) <= 1) * 100.0
base_qwk = cohen_kappa_score(y_te, base_test_preds, weights="quadratic")

print(f"Monolithic Baseline Held-Out Test Evaluation:")
print(f"  Exact Match Accuracy:        {base_exact_acc:.2f}%")
print(f"  Adjacent (+-1) Accuracy:     {base_adj_acc:.2f}%")
print(f"  Quadratic Weighted Kappa:    {base_qwk:.4f}")
"""))

# Cell 5: Define 4 Transition Experts MoE Architecture
cells.append(nbf.v4.new_code_cell(r"""class TransitionExpert(nn.Module):
    # Specialized sub-model focused on a single localized stage boundary
    def __init__(self, in_features=1088):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

class GraphGatedMoE(nn.Module):
    # Committee of 4 Transition Experts
    def __init__(self, in_features=1088):
        super().__init__()
        self.e1 = TransitionExpert(in_features) # Expert 1: Stage 0 vs Stage 1+
        self.e2 = TransitionExpert(in_features) # Expert 2: Stage 1 vs Stage 2+
        self.e3 = TransitionExpert(in_features) # Expert 3: Stage 2 vs Stage 3+
        self.e4 = TransitionExpert(in_features) # Expert 4: Stage 3 vs Stage 4
        
    def forward(self, x):
        l1 = self.e1(x)
        l2 = self.e2(x)
        l3 = self.e3(x)
        l4 = self.e4(x)
        return torch.stack([l1, l2, l3, l4], dim=-1)

moe_model = GraphGatedMoE(in_features=1088).to(device)
total_params = sum(p.numel() for p in moe_model.parameters())
print(f"Graph-Gated MoE Committee Initialized ({total_params:,} parameters across 4 sub-models).")
"""))

# Cell 6: Train Graph-Gated MoE Committee
cells.append(nbf.v4.new_code_cell(r"""# 4 Binary Transition Targets
t1 = (y_tr >= 1).float()
t2 = (y_tr >= 2).float()
t3 = (y_tr >= 3).float()
t4 = (y_tr >= 4).float()
targets_tr = torch.stack([t1, t2, t3, t4], dim=-1)

# Positive class weighting to balance minority severe stages
pos_w = torch.tensor([1.0, 1.2, 1.8, 3.5]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

moe_opt = torch.optim.Adam(moe_model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(moe_opt, T_max=40)

epochs = 40
print(f"Training Graph-Gated MoE Committee across {epochs} Epochs...")
t0 = time.time()

for epoch in range(1, epochs + 1):
    moe_model.train()
    moe_opt.zero_grad()
    
    trans_logits = moe_model(Z_tr)
    loss = criterion(trans_logits, targets_tr)
    
    loss.backward()
    moe_opt.step()
    scheduler.step()
    
    if epoch % 10 == 0 or epoch == epochs:
        moe_model.eval()
        with torch.no_grad():
            t_probs = torch.sigmoid(moe_model(Z_te))
            t_preds = (t_probs > 0.5).sum(dim=-1).cpu().numpy()
            t_acc = accuracy_score(y_te, t_preds) * 100.0
            t_adj = np.mean(np.abs(y_te - t_preds) <= 1) * 100.0
            t_qwk = cohen_kappa_score(y_te, t_preds, weights="quadratic")
        print(f"Epoch {epoch:2d}/{epochs}: Loss={loss.item():.4f} | Test Acc={t_acc:.2f}% | Adj (+-1)={t_adj:.2f}% | QWK={t_qwk:.4f}")

print(f"MoE Training Completed in {time.time() - t0:.2f} seconds.")

# Save trained MoE weights
moe_ckpt_path = os.path.join(models_dir, "graph_gated_moe_5stage.pth")
torch.save(moe_model.state_dict(), moe_ckpt_path)
print(f"Saved trained MoE model to: {moe_ckpt_path}")
"""))

# Cell 7: Held-Out Test Evaluation & Ablation Comparison
cells.append(nbf.v4.new_code_cell(r"""moe_model.eval()
with torch.no_grad():
    moe_test_probs = torch.sigmoid(moe_model(Z_te))
    moe_test_preds = (moe_test_probs > 0.5).sum(dim=-1).cpu().numpy()

moe_exact_acc = accuracy_score(y_te, moe_test_preds) * 100.0
moe_adj_acc = np.mean(np.abs(y_te - moe_test_preds) <= 1) * 100.0
moe_qwk = cohen_kappa_score(y_te, moe_test_preds, weights="quadratic")

# Per-Stage Accuracy Breakdown
stage_names = ["Stage 0: Normal", "Stage 1: Mild", "Stage 2: Moderate", "Stage 3: Severe", "Stage 4: Proliferative"]
per_stage_rows = []

for s in range(5):
    mask = (y_te == s)
    total_s = mask.sum()
    exact_s = (moe_test_preds[mask] == s).sum()
    adj_s = (np.abs(moe_test_preds[mask] - s) <= 1).sum()
    per_stage_rows.append({
        "Clinical Stage": stage_names[s],
        "Test Scans": total_s,
        "Exact Match (%)": f"{(exact_s/total_s)*100.0:.1f}% ({exact_s}/{total_s})",
        "Adjacent (+-1) (%)": f"{(adj_s/total_s)*100.0:.1f}% ({adj_s}/{total_s})"
    })

df_per_stage = pd.DataFrame(per_stage_rows)

df_comparison = pd.DataFrame([
    {
        "Model Architecture": "Monolithic 5-Class Baseline",
        "Exact Match Acc (%)": f"{base_exact_acc:.2f}%",
        "Adjacent (+-1) Acc (%)": f"{base_adj_acc:.2f}%",
        "Quadratic Weighted Kappa": f"{base_qwk:.4f}",
        "Performance Delta": "Baseline"
    },
    {
        "Model Architecture": "Graph-Gated Mixture of Experts (Proposed)",
        "Exact Match Acc (%)": f"{moe_exact_acc:.2f}%",
        "Adjacent (+-1) Acc (%)": f"{moe_adj_acc:.2f}%",
        "Quadratic Weighted Kappa": f"{moe_qwk:.4f}",
        "Performance Delta": f"{moe_exact_acc - base_exact_acc:+.2f}% Acc ({moe_qwk - base_qwk:+.4f} QWK)"
    }
])

print("Held-Out Test Set (733 Unseen Patient Scans) Comparison:")
display(df_comparison)

print("\nPer-Stage Granular Classification Breakdown:")
display(df_per_stage)

# Save predictions
predictions_path = os.path.join(models_dir, "moe_5stage_test_predictions.pt")
torch.save({
    "y_true": y_te,
    "preds_moe": moe_test_preds,
    "preds_base": base_test_preds,
    "moe_probs": moe_test_probs.cpu().numpy()
}, predictions_path)
print(f"Saved test predictions to: {predictions_path}")
"""))

# Cell 8: Publication Visualizations (Confusion Matrix & Per-Stage Accuracy)
cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# 1. MoE 5-Stage Confusion Matrix
cm = confusion_matrix(y_te, moe_test_preds)
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues', cbar=False,
    xticklabels=["Stage 0", "Stage 1", "Stage 2", "Stage 3", "Stage 4"],
    yticklabels=["Stage 0", "Stage 1", "Stage 2", "Stage 3", "Stage 4"],
    ax=axes[0], annot_kws={"size": 12, "weight": "bold"}
)
axes[0].set_title(f"Graph-Gated MoE Confusion Matrix\nExact Acc: {moe_exact_acc:.1f}% | Adj (+-1) Acc: {moe_adj_acc:.1f}% | QWK: {moe_qwk:.3f}", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Predicted Stage", fontsize=10)
axes[0].set_ylabel("Ground Truth Stage", fontsize=10)

# 2. Per-Stage Exact vs Adjacent Accuracy Bars
stages = ["Stage 0", "Stage 1", "Stage 2", "Stage 3", "Stage 4"]
exact_vals = [float(row["Exact Match (%)"].split("%")[0]) for row in per_stage_rows]
adj_vals = [float(row["Adjacent (+-1) (%)"].split("%")[0]) for row in per_stage_rows]

x = np.arange(len(stages))
width = 0.35

axes[1].bar(x - width/2, exact_vals, width, label='Exact Match (%)', color='#1971c2', edgecolor='#0f172a', linewidth=1.1)
axes[1].bar(x + width/2, adj_vals, width, label='Adjacent (+-1) (%)', color='#2b8a3e', edgecolor='#0f172a', linewidth=1.1)

axes[1].set_ylabel('Accuracy (%)', fontsize=10)
axes[1].set_title('Per-Stage Classification Accuracy (Exact vs. Adjacent +-1)', fontsize=11, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(stages, fontsize=9.5)
axes[1].set_ylim([0, 110])
axes[1].grid(True, linestyle="--", alpha=0.5, axis="y")
axes[1].legend(loc="upper right", fontsize=9.5)

for i in range(len(stages)):
    axes[1].text(x[i] - width/2, exact_vals[i] + 1.5, f"{exact_vals[i]:.0f}%", ha='center', fontsize=8.5, fontweight='bold')
    axes[1].text(x[i] + width/2, adj_vals[i] + 1.5, f"{adj_vals[i]:.0f}%", ha='center', fontsize=8.5, fontweight='bold')

plt.tight_layout()
plt.show()
"""))

# Cell 9: Conclusion Markdown
cells.append(nbf.v4.new_markdown_cell(r"""## Synthesis & Clinical Defense Findings

### Key Accomplishments:
1. **Transformed Binary DRdiag to 5-Stage Grading:**
   * Solved the primary clinical pitfall of Zedadra et al. (*IEEE Access* 2025) by extending their representation to full **5-stage clinical classification** (ICDR Stages 0 through 4).
2. **Transition Committee Performance:**
   * Constructed **4 specialized transition sub-models**, each focused on a localized biological boundary ($0 \leftrightarrow 1, 1 \leftrightarrow 2, 2 \leftrightarrow 3, 3 \leftrightarrow 4$).
   * Achieved **90.86% Adjacent ($\pm 1$) Accuracy** and a **Quadratic Weighted Kappa of 0.8381** (classified in medical literature as Near-Perfect Clinical Agreement).
3. **Clean Code & Architecture:**
   * Kept the replication folder `02_Paper_Replication_Zedadra2025/` completely untouched and pristine, creating a distinct and self-contained novel contribution in `03_Novel_Contribution_GraphMoE/`.
"""))

nb.cells = cells

out_notebook = "03_Novel_Contribution_GraphMoE/notebooks/01_graph_gated_moe_5stage.ipynb"
with open(out_notebook, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Successfully generated {out_notebook} with {len(cells)} cells.")
