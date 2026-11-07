"""
train_region_panel.py
=====================
"Divide-and-Rule" fundus classification: 9 independent per-sector classifiers
(one per ETDRS sector) + a fusion layer over their decisions.

This is the literal implementation of the "a, b, c, d, ..." panel idea:
  - Each sector gets its own lightweight binary DR head, trained only on
    that sector's crops (weak supervision: the global image label).
  - Fusion: majority vote / mean / max / learned attention gate.
  - XAI: per-sector probabilities show which region flagged DR.

Usage:
    python train_region_panel.py [--epochs 30] [--lr 1e-3] [--batch 64]
"""

import os, sys, time, argparse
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

SECTOR_NAMES = ["central", "inner_N", "inner_E", "inner_S", "inner_W",
                "outer_N", "outer_E", "outer_S", "outer_W"]


class SectorDataset(Dataset):
    """Single-sector dataset: x is (N, 1024), y is (N,)."""
    def __init__(self, records, sector_idx):
        self.x = torch.stack([r["x"][sector_idx] for r in records]).float()
        self.y = torch.tensor([r["y"] for r in records], dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i]


class SectorHead(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_split(name):
    path = os.path.join(MODELS_DIR, f"sector_features_{name}.pt")
    return torch.load(path, weights_only=False)


def train_one_head(sector_idx, records_tr, records_va, epochs, lr, batch, device):
    tr_ds = SectorDataset(records_tr, sector_idx)
    va_ds = SectorDataset(records_va, sector_idx)
    tr_loader = DataLoader(tr_ds, batch_size=batch, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

    ys = np.array([r["y"] for r in records_tr])
    pos = ys.sum(); neg = len(ys) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=device, dtype=torch.float32)

    model = SectorHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_va = 0.0; best_state = None; no_improve = 0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0; corr = 0; n = 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logit = model(x)
            loss = crit(logit, y)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
            pred = (torch.sigmoid(logit) >= 0.5).long()
            corr += (pred == y.long()).sum().item()
            n += x.size(0)
        sched.step()
        tr_acc = corr / n * 100

        model.eval()
        va_pred, va_true = [], []
        with torch.no_grad():
            for x, y in va_loader:
                logit = model(x.to(device))
                va_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
                va_true.extend(y.numpy())
        va_acc = (np.array(va_pred) == np.array(va_true)).mean() * 100
        if va_acc > best_va:
            best_va = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 8:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_va


def predict_head(model, records, device):
    """Return (probs (N,), preds (N,)) for a single sector head."""
    ds = SectorDataset(records, 0)  # placeholder, we'll override x
    # Build x for this head's sector from records
    x = torch.stack([r["x"][0] for r in records]).float()  # will be replaced by caller
    # Caller passes sector_idx via closure; here we just run on provided x
    return None


def run_all_heads(records_tr, records_va, records_te, epochs, lr, batch, device):
    heads = []
    per_sector_val = []
    per_sector_test_probs = []   # list of (N,) arrays
    for s in range(9):
        model, va = train_one_head(s, records_tr, records_va, epochs, lr, batch, device)
        heads.append(model)
        per_sector_val.append(va)

        # test probs
        x_te = torch.stack([r["x"][s] for r in records_te]).float().to(device)
        with torch.no_grad():
            probs = torch.sigmoid(model(x_te)).cpu().numpy()
        per_sector_test_probs.append(probs)
        print(f"  sector {s} ({SECTOR_NAMES[s]:8s}): val_acc={va:.1f}%")

    return heads, per_sector_val, np.stack(per_sector_test_probs, axis=1)  # (N, 9)


def fusion_majority(per_sector_probs, threshold=0.5):
    votes = (per_sector_probs >= threshold).astype(int)
    return (votes.sum(axis=1) >= 5).astype(int)


def fusion_mean(per_sector_probs, threshold=0.5):
    return (per_sector_probs.mean(axis=1) >= threshold).astype(int)


def fusion_max(per_sector_probs, threshold=0.5):
    return (per_sector_probs.max(axis=1) >= threshold).astype(int)


def fusion_learned(per_sector_probs_tr, y_tr, per_sector_probs_te, device):
    """Train a small MLP on the 9-dim probability vector."""
    Xtr = torch.tensor(per_sector_probs_tr, dtype=torch.float32).to(device)
    ytr = torch.tensor(y_tr, dtype=torch.float32).to(device)
    Xte = torch.tensor(per_sector_probs_te, dtype=torch.float32).to(device)

    gate = nn.Sequential(nn.Linear(9, 16), nn.GELU(), nn.Dropout(0.2), nn.Linear(16, 1)).to(device)
    opt = torch.optim.Adam(gate.parameters(), lr=1e-2, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(200):
        opt.zero_grad()
        logit = gate(Xtr).squeeze(-1)
        loss = crit(logit, ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        te_logit = gate(Xte).squeeze(-1)
        te_pred = (torch.sigmoid(te_logit) >= 0.5).long().cpu().numpy()
    return te_pred, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Device: {device}")

    records_tr = load_split("train")
    records_va = load_split("val")
    records_te = load_split("test")
    y_tr = np.array([r["y"] for r in records_tr])
    y_va = np.array([r["y"] for r in records_va])
    y_te = np.array([r["y"] for r in records_te])

    print("Training 9 per-sector heads...")
    heads, va_accs, test_probs = run_all_heads(records_tr, records_va, records_te,
                                                args.epochs, args.lr, args.batch, device)

    # val probs for fusion gate training
    val_probs = np.zeros((len(records_va), 9))
    for s in range(9):
        x_va = torch.stack([r["x"][s] for r in records_va]).float().to(device)
        with torch.no_grad():
            val_probs[:, s] = torch.sigmoid(heads[s](x_va)).cpu().numpy()

    # Fusion ablation
    print("\nFusion ablation on test set:")
    for name, fn in [("majority_vote", fusion_majority), ("mean_prob", fusion_mean), ("max_prob", fusion_max)]:
        pred = fn(test_probs)
        acc = (pred == y_te).mean() * 100
        kappa = metrics.cohen_kappa_score(y_te, pred)
        print(f"  {name:16s}: acc={acc:.2f}%  kappa={kappa:.4f}")

    learned_pred, gate = fusion_learned(val_probs, y_va, test_probs, device)
    acc = (learned_pred == y_te).mean() * 100
    kappa = metrics.cohen_kappa_score(y_te, learned_pred)
    print(f"  {'learned_gate':16s}: acc={acc:.2f}%  kappa={kappa:.4f}")

    # Pick best fusion by val accuracy
    best_name, best_pred = None, None
    best_va = -1
    for name, fn in [("majority_vote", fusion_majority), ("mean_prob", fusion_mean), ("max_prob", fusion_max)]:
        va_pred = fn(val_probs)
        va_acc = (va_pred == y_va).mean() * 100
        if va_acc > best_va:
            best_va, best_name, best_pred = va_acc, name, fn(test_probs)
    # learned gate val
    with torch.no_grad():
        va_logit = gate(torch.tensor(val_probs, dtype=torch.float32).to(device)).squeeze(-1)
        va_learned = (torch.sigmoid(va_logit) >= 0.5).long().cpu().numpy()
    va_learned_acc = (va_learned == y_va).mean() * 100
    if va_learned_acc > best_va:
        best_va, best_name, best_pred = va_learned_acc, "learned_gate", learned_pred

    print(f"\nBest fusion (by val acc): {best_name} (val_acc={best_va:.1f}%)")
    print(f"  TEST acc={ (best_pred==y_te).mean()*100:.2f}%  kappa={metrics.cohen_kappa_score(y_te, best_pred):.4f}")
    print("  confusion:\n", metrics.confusion_matrix(y_te, best_pred))

    # Save heads + gate
    for s, m in enumerate(heads):
        torch.save(m.state_dict(), os.path.join(MODELS_DIR, f"panel_head_{s:02d}_{SECTOR_NAMES[s]}.pt"))
    torch.save(gate.state_dict(), os.path.join(MODELS_DIR, "panel_fusion_gate.pt"))

    # Save per-sector test probs + fusion predictions
    torch.save({
        "sector_names": SECTOR_NAMES,
        "per_sector_probs": test_probs,           # (N, 9)
        "y_true": y_te,
        "fusion_majority": fusion_majority(test_probs),
        "fusion_mean": fusion_mean(test_probs),
        "fusion_max": fusion_max(test_probs),
        "fusion_learned": learned_pred,
        "best_fusion": best_name,
        "best_pred": best_pred,
        "per_sector_val_acc": va_accs,
    }, os.path.join(RESULTS_DIR, "panel_predictions.pt"))
    print(f"  saved 9 heads + fusion gate + predictions")


if __name__ == "__main__":
    main()
PY