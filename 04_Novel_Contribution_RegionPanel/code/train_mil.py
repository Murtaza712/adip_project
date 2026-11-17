"""
train_mil.py
Attention-based Deep Multiple Instance Learning over the 9 ETDRS sectors.

Architecture (Ilse et al., 2018):
    h_i  = tanh(W h_i)              (per-sector embedding)
    a_i  = softmax( w^T (tanh(V h_i) ⊙ sigmoid(U h_i)) )   # gated attention
    z    = sum_i a_i h_i
    logit = Linear(z)

Baselines compared: mean-pooling, max-pooling, gated-attention (the money model).

Usage:
    python train_mil.py [--pool {mean,max,attention}] [--epochs 40] [--lr 1e-3]
"""

import os, sys, time, argparse, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn import metrics

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Default feature prefix and input dim (overridable via CLI)
DEFAULT_FEAT_PREFIX = "sector_features"
DEFAULT_IN_DIM = 1024

# Globals (set from CLI in main)
FEAT_PREFIX = DEFAULT_FEAT_PREFIX
IN_DIM = DEFAULT_IN_DIM


class SectorBagDataset(Dataset):
    def __init__(self, records):
        self.records = records
    def __len__(self):
        return len(self.records)
    def __getitem__(self, idx):
        r = self.records[idx]
        x = r["x"].float()                      # (9, 1024)
        y = torch.tensor(r["y"], dtype=torch.float32)
        return x, y


class MeanPoolMIL(nn.Module):
    def __init__(self, in_dim=1024, hidden=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2))
        self.cls = nn.Linear(hidden, 1)
    def forward(self, x):                        # (B, K, D)
        h = self.enc(x)                          # (B, K, H)
        z = h.mean(dim=1)                        # (B, H)
        return self.cls(z).squeeze(-1), None


class MaxPoolMIL(nn.Module):
    def __init__(self, in_dim=1024, hidden=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2))
        self.cls = nn.Linear(hidden, 1)
    def forward(self, x):
        h = self.enc(x)
        z, _ = h.max(dim=1)
        return self.cls(z).squeeze(-1), None


class AttentionMIL(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, attn_hidden=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2))
        self.V = nn.Linear(hidden, attn_hidden)
        self.U = nn.Linear(hidden, attn_hidden)
        self.w = nn.Linear(attn_hidden, 1)
        self.cls = nn.Linear(hidden, 1)
    def forward(self, x):
        h = self.enc(x)                          # (B, K, H)
        a = torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))  # gated
        a = self.w(a).squeeze(-1)                # (B, K)
        a = torch.softmax(a, dim=1)               # attention weights
        z = (a.unsqueeze(-1) * h).sum(dim=1)     # (B, H)
        return self.cls(z).squeeze(-1), a


class GlobalLocalMaxPoolMIL(nn.Module):
    """Combines the 9 local ETDRS sector crops (Max-Pool MIL) with the global full-retina embedding."""
    def __init__(self, in_dim=1024, hidden=256):
        super().__init__()
        self.sec_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2))
        self.glob_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2))
        self.sec_cls = nn.Linear(hidden, 1)
        self.glob_cls = nn.Linear(hidden, 1)
        self.alpha = nn.Parameter(torch.tensor(0.0))
    def forward(self, x):                        # x: (B, 10, D) where [:, :9] = sectors, [:, 9] = global
        x_sec, x_glob = x[:, :9, :], x[:, 9, :]
        h_sec = self.sec_enc(x_sec)              # (B, 9, H)
        sec_logits = self.sec_cls(h_sec).squeeze(-1)  # (B, 9) per-sector evidence
        z_sec, _ = h_sec.max(dim=1)
        logit_local = self.sec_cls(z_sec).squeeze(-1)
        h_glob = self.glob_enc(x_glob)           # (B, H)
        logit_global = self.glob_cls(h_glob).squeeze(-1)
        w = torch.sigmoid(self.alpha)
        logit = (1.0 - w) * logit_global + w * logit_local
        return logit, torch.softmax(sec_logits, dim=-1)


def make_model(pool, in_dim=1024):
    if pool == "mean":
        return MeanPoolMIL(in_dim)
    if pool == "max":
        return MaxPoolMIL(in_dim)
    if pool == "global_local_max":
        return GlobalLocalMaxPoolMIL(in_dim)
    return AttentionMIL(in_dim)


def load_split(name):
    path = os.path.join(MODELS_DIR, f"{FEAT_PREFIX}_{name}.pt")
    return torch.load(path, weights_only=False)


def train_one(pool, epochs, lr, batch, device, in_dim=1024, patience=8):
    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")
    tr_loader = DataLoader(SectorBagDataset(tr), batch_size=batch, shuffle=True)
    va_loader = DataLoader(SectorBagDataset(va), batch_size=64, shuffle=False)
    te_loader = DataLoader(SectorBagDataset(te), batch_size=64, shuffle=False)

    # class balance
    ys = np.array([r["y"] for r in tr])
    pos = ys.sum(); neg = len(ys) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=device, dtype=torch.float32)

    model = make_model(pool, in_dim=in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_acc = 0.0; best_state = None; no_improve = 0
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0; correct = 0; n = 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logit, _ = model(x)
            loss = crit(logit, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * x.size(0)
            pred = (torch.sigmoid(logit) >= 0.5).long()
            correct += (pred == y.long()).sum().item()
            n += x.size(0)
        sched.step()
        tr_acc = correct / n * 100

        # val
        model.eval()
        va_pred, va_true = [], []
        with torch.no_grad():
            for x, y in va_loader:
                logit, _ = model(x.to(device))
                va_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
                va_true.extend(y.numpy())
        va_acc = (np.array(va_pred) == np.array(va_true)).mean() * 100
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        pass
        if no_improve >= patience:
            pass
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Test
    te_pred, te_true, te_attn = [], [], []
    with torch.no_grad():
        for x, y in te_loader:
            logit, attn = model(x.to(device))
            te_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
            te_true.extend(y.numpy())
            if attn is not None:
                te_attn.extend(attn.cpu().numpy())
    te_pred = np.array(te_pred); te_true = np.array(te_true)
    acc = (te_pred == te_true).mean() * 100
    kappa = metrics.cohen_kappa_score(te_true, te_pred)
    cm = metrics.confusion_matrix(te_true, te_pred)
    pass
    pass

    # Save
    ckpt = os.path.join(MODELS_DIR, f"mil_{pool}.pt")
    torch.save({"state": model.state_dict(), "pool": pool, "val_acc": best_val_acc}, ckpt)
    pred_path = os.path.join(RESULTS_DIR, f"mil_{pool}_predictions.pt")
    torch.save({"y_true": te_true, "preds": te_pred,
                "attn": np.array(te_attn) if te_attn else None}, pred_path)
    pass
    return model, acc, kappa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="attention", choices=["mean", "max", "attention"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--in-dim", type=int, default=DEFAULT_IN_DIM, help="sector embedding dim (1024 for DenseNet, 384 for DINOv3)")
    ap.add_argument("--feat-prefix", default=DEFAULT_FEAT_PREFIX, help="feature file prefix (sector_features or sector_features_dinov3)")
    args = ap.parse_args()

    global FEAT_PREFIX, IN_DIM
    FEAT_PREFIX = args.feat_prefix
    IN_DIM = args.in_dim

    device = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Device: {device}  pool={args.pool}  in_dim={IN_DIM}  feat_prefix={FEAT_PREFIX}")
    train_one(args.pool, args.epochs, args.lr, args.batch, device, in_dim=IN_DIM)


if __name__ == "__main__":
    main()