"""
train_odir_mil.py
=================
Empirical evaluation of High-Resolution ETDRS 9-Sector Region-Panel Multiple Instance Learning
on the ODIR-5K dataset (raw 2000x2000+ camera images).

Compares:
  1. Standalone Global Full-Retina CNN (DenseNet-121 1024-D)
  2. Standalone Local 9-Sector MIL (Max-Pool & Attention)
  3. Global + Local Multi-Scale 4-2-1 Region-Panel Network

Evaluates on:
  - Binary DR Screening (Stage 0 vs Stages 1-4)
  - 5-Stage Multi-Class DR Grading (Stages 0-4)
"""

import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn import metrics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =========================================================================
# Model 1: Standalone Global CNN Classifier
# =========================================================================
class GlobalCNNBaseline(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, n_classes=5, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, n_classes)
        )
    def forward(self, x_glob):
        return self.net(x_glob)


# =========================================================================
# Model 2: Standalone Local 9-Sector MIL
# =========================================================================
class LocalSectorMIL(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, n_classes=5, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU()
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x_loc):
        xl = self.norm(x_loc)
        h = self.enc(xl) # (B, 9, H)
        h_max = h.max(dim=1).values
        w = torch.softmax(self.attn(h), dim=1)
        h_attn = (w * h).sum(dim=1)
        return self.head(torch.cat([h_max, h_attn], dim=-1))


# =========================================================================
# Model 3: Global + Local Multi-Scale 4-2-1 Region-Panel Net
# =========================================================================
class GlobalLocalMultiScaleODIRNet(nn.Module):
    def __init__(self, d_glob=1024, d_loc=1024, hidden=256, sec_bottleneck=64, dropout=0.3, n_classes=5):
        super().__init__()
        self.norm_g = nn.LayerNorm(d_glob)
        self.norm_l = nn.LayerNorm(d_loc)

        self.glob_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_glob, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.glob_head = nn.Linear(hidden, n_classes)

        self.sec_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_loc, sec_bottleneck),
            nn.GELU(),
        )
        self.sec_stage_logits = nn.Linear(sec_bottleneck, n_classes)
        self.q_proj = nn.Linear(hidden, sec_bottleneck)

        self.res_proj = nn.Sequential(
            nn.LayerNorm(sec_bottleneck * 4),
            nn.Dropout(dropout),
            nn.Linear(sec_bottleneck * 4, hidden),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Sigmoid(),
        )
        self.final_head = nn.Linear(hidden, n_classes)

    def forward(self, x_glob, x_loc):
        xg = self.norm_g(F.normalize(x_glob, dim=-1))
        xl = self.norm_l(F.normalize(x_loc, dim=-1))

        h_g = self.glob_enc(xg)
        h_s = self.sec_enc(xl)

        s_top1 = h_s.max(dim=1).values
        s_top2 = torch.topk(h_s, k=2, dim=1).values.mean(dim=1)
        s_top4 = torch.topk(h_s, k=4, dim=1).values.mean(dim=1)

        q = self.q_proj(h_g).unsqueeze(1)
        attn_w = torch.softmax((q * h_s).sum(dim=-1) / (h_s.size(-1) ** 0.5), dim=1)
        s_attn = (attn_w.unsqueeze(-1) * h_s).sum(dim=1)

        s_multi = self.res_proj(torch.cat([s_top1, s_top2, s_top4, s_attn], dim=-1))
        g = self.gate(torch.cat([h_g, s_multi], dim=-1))
        h_fused = h_g + g * s_multi

        sec_logits = self.sec_stage_logits(h_s)
        sec_logit_max = sec_logits.max(dim=1).values
        sec_logit_top4 = torch.topk(sec_logits, k=4, dim=1).values.mean(dim=1)

        logits = self.final_head(h_fused) + 0.5 * self.glob_head(h_g) + 0.25 * sec_logit_max + 0.25 * sec_logit_top4
        return logits, attn_w


def ordinal_emd_loss(logits, y, n_classes=5):
    probs = F.softmax(logits, dim=-1)
    cdf_pred = torch.cumsum(probs, dim=-1)
    y_onehot = F.one_hot(y, num_classes=n_classes).float()
    cdf_true = torch.cumsum(y_onehot, dim=-1)
    return torch.mean(torch.sum((cdf_pred - cdf_true) ** 2, dim=-1))


def qwk_soft_loss(logits, y, n_classes=5):
    probs = F.softmax(logits, dim=-1)
    classes = torch.arange(n_classes, device=logits.device, dtype=torch.float32)
    w = (classes.unsqueeze(0) - classes.unsqueeze(1)).pow(2) / ((n_classes - 1) ** 2)
    y_onehot = F.one_hot(y, num_classes=n_classes).float()
    num = torch.sum(w * (probs.T @ y_onehot))
    hist_p = probs.sum(dim=0, keepdim=True)
    hist_y = y_onehot.sum(dim=0, keepdim=True)
    expected = (hist_p.T @ hist_y) / logits.size(0)
    den = torch.sum(w * expected) + 1e-7
    return num / den


def compute_metrics(y_true, y_pred):
    acc = float(metrics.accuracy_score(y_true, y_pred))
    adj = float(np.mean(np.abs(y_true - y_pred) <= 1))
    qwk = float(metrics.cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    f1_m = float(metrics.f1_score(y_true, y_pred, average="macro"))
    f1_w = float(metrics.f1_score(y_true, y_pred, average="weighted"))
    return {"acc": acc, "adj_acc": adj, "qwk": qwk, "macro_f1": f1_m, "weighted_f1": f1_w}


def print_stage_table(y_true, y_pred):
    cm = metrics.confusion_matrix(y_true, y_pred)
    names = ["0 - Normal", "1 - Mild", "2 - Moderate", "3 - Severe", "4 - Proliferative"]
    print("-" * 80)
    print(f"{'Stage':22s} | {'Support':7s} | {'Recall (Hit Rate)':18s} | {'Adj (±1)':10s} | {'Precision':10s} | {'F1':10s}")
    print("-" * 80)
    for c in range(len(cm)):
        tot = int(np.sum(y_true == c))
        cor = int(cm[c, c])
        rec = cor / tot if tot > 0 else 0.0
        adj = float(np.mean(np.abs(y_true[y_true == c] - y_pred[y_true == c]) <= 1)) if tot > 0 else 0.0
        p_tot = int(np.sum(y_pred == c))
        prec = cor / p_tot if p_tot > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        print(f"{names[c]:22s} | {tot:7d} | {rec*100:6.2f}% ({cor:3d}/{tot:3d}) | {adj*100:6.2f}%    | {prec*100:6.2f}%    | {f1*100:6.2f}%")
    print("-" * 80)


def load_odir_split(split, device):
    p = os.path.join(MODELS_DIR, f"odir_features_{split}.pt")
    d = torch.load(p, weights_only=False)
    return d["x_glob"].to(device), d["x_loc"].to(device), d["y_stage"].to(device), d["y_bin"].to(device)


def run_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    xg_tr, xl_tr, ys_tr, yb_tr = load_odir_split("train", device)
    xg_va, xl_va, ys_va, yb_va = load_odir_split("val", device)
    xg_te, xl_te, ys_te, yb_te = load_odir_split("test", device)

    print(f"Train: {len(ys_tr)}  Val: {len(ys_va)}  Test: {len(ys_te)}")

    # =====================================================================
    # Part 1: Binary DR Screening Evaluation (Normal vs DR)
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 1: BINARY DR SCREENING BENCHMARK (Normal Stage 0 vs Any DR Stages 1-4)")
    print("=" * 80)

    for mode in ["Global CNN", "Local 9-Sector MIL", "Global + Local 4-2-1"]:
        torch.manual_seed(42)
        np.random.seed(42)
        if mode == "Global CNN":
            m = GlobalCNNBaseline(in_dim=1024, n_classes=2).to(device)
            forward_fn = lambda xg, xl: m(xg)
        elif mode == "Local 9-Sector MIL":
            m = LocalSectorMIL(in_dim=1024, n_classes=2).to(device)
            forward_fn = lambda xg, xl: m(xl)
        else:
            m = GlobalLocalMultiScaleODIRNet(d_glob=1024, d_loc=1024, n_classes=2).to(device)
            forward_fn = lambda xg, xl: m(xg, xl)[0]

        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        best_va = 0.0
        best_te_preds = None

        y_bin_tr = yb_tr.long()
        y_bin_va = yb_va.long()
        y_bin_te = yb_te.long()

        for ep in range(1, 41):
            m.train()
            perm = torch.randperm(len(y_bin_tr), device=device)
            for i in range(0, len(y_bin_tr), 64):
                idx = perm[i:i+64]
                opt.zero_grad()
                out = forward_fn(xg_tr[idx], xl_tr[idx])
                loss = F.cross_entropy(out, y_bin_tr[idx])
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                va_out = forward_fn(xg_va, xl_va)
                va_acc = (va_out.argmax(-1) == y_bin_va).float().mean().item()
                if va_acc > best_va:
                    best_va = va_acc
                    te_out = forward_fn(xg_te, xl_te)
                    best_te_preds = te_out.argmax(-1).cpu().numpy()

        y_t = y_bin_te.cpu().numpy()
        acc = metrics.accuracy_score(y_t, best_te_preds)
        auc = metrics.roc_auc_score(y_t, best_te_preds)
        sens = metrics.recall_score(y_t, best_te_preds)
        spec = float(np.sum((y_t == 0) & (best_te_preds == 0)) / np.sum(y_t == 0))
        kappa = metrics.cohen_kappa_score(y_t, best_te_preds)
        print(f"{mode:25s} | Test Acc: {acc*100:.2f}% | Sensitivity: {sens*100:.2f}% | Specificity: {spec*100:.2f}% | AUC: {auc*100:.2f}% | Kappa: {kappa:.4f}")

    # =====================================================================
    # Part 2: 5-Stage ICDR Classification Benchmark (Stages 0-4)
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 2: 5-STAGE ICDR SEVERITY BENCHMARK (Stages 0 - 4)")
    print("=" * 80)

    for mode in ["Global CNN", "Local 9-Sector MIL", "Global + Local 4-2-1"]:
        torch.manual_seed(42)
        np.random.seed(42)
        if mode == "Global CNN":
            m = GlobalCNNBaseline(in_dim=1024, n_classes=5).to(device)
            forward_fn = lambda xg, xl: m(xg)
        elif mode == "Local 9-Sector MIL":
            m = LocalSectorMIL(in_dim=1024, n_classes=5).to(device)
            forward_fn = lambda xg, xl: m(xl)
        else:
            m = GlobalLocalMultiScaleODIRNet(d_glob=1024, d_loc=1024, n_classes=5).to(device)
            forward_fn = lambda xg, xl: m(xg, xl)[0]

        opt = torch.optim.AdamW(m.parameters(), lr=6e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        best_score = -1.0
        best_te_preds = None

        for ep in range(1, 61):
            m.train()
            perm = torch.randperm(len(ys_tr), device=device)
            for i in range(0, len(ys_tr), 64):
                idx = perm[i:i+64]
                opt.zero_grad()
                out = forward_fn(xg_tr[idx], xl_tr[idx])
                loss = (
                    F.cross_entropy(out, ys_tr[idx], label_smoothing=0.03)
                    + 0.4 * ordinal_emd_loss(out, ys_tr[idx])
                    + 0.3 * qwk_soft_loss(out, ys_tr[idx])
                )
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                va_out = forward_fn(xg_va, xl_va)
                va_acc = float((va_out.argmax(-1) == ys_va).float().mean().item())
                va_qwk = float(metrics.cohen_kappa_score(ys_va.cpu().numpy(), va_out.argmax(-1).cpu().numpy(), weights="quadratic"))
                score = va_acc + 0.5 * va_qwk
                if score > best_score:
                    best_score = score
                    te_out = forward_fn(xg_te, xl_te)
                    best_te_preds = te_out.argmax(-1).cpu().numpy()

        y_true = ys_te.cpu().numpy()
        m_eval = compute_metrics(y_true, best_te_preds)
        print(f"\n[{mode}] Test Exact Acc: {m_eval['acc']*100:.2f}% | Adj(±1): {m_eval['adj_acc']*100:.2f}% | QWK: {m_eval['qwk']:.4f} | MacroF1: {m_eval['macro_f1']:.4f}")
        print_stage_table(y_true, best_te_preds)


if __name__ == "__main__":
    run_benchmark()
