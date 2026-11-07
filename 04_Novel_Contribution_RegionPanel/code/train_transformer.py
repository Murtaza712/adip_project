"""
train_transformer.py
====================
Transformer over ETDRS 9-sector embeddings.

Instead of pooling sectors independently (mean/max/attention), this treats
the 9 sector embeddings as a sequence and runs a small transformer encoder
so sectors can attend to each other. A learnable CLS token aggregates.

Architecture:
    9 x 1024 sector embeddings
        -> Linear(1024, 256)  (input projection)
        -> + CLS token (10 tokens) + positional embedding
        -> 2-layer TransformerEncoder (4-head MHA, FFN 512, GELU)
        -> CLS token -> Linear(256, 1) -> binary DR logit

Usage:
    python train_transformer.py [--epochs 40] [--lr 1e-3] [--batch 64]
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


class TransformerMIL(nn.Module):
    def __init__(self, in_dim=1024, d_model=256, nhead=4, num_layers=2,
                 dim_ff=512, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.zeros(1, 10, d_model))  # 9 sectors + CLS
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.cls_head = nn.Linear(d_model, 1)

    def forward(self, x):                        # x: (B, 9, 1024)
        B = x.size(0)
        x = self.input_proj(x)                   # (B, 9, d_model)
        cls = self.cls_token.expand(B, -1, -1)   # (B, 1, d_model)
        x = torch.cat([cls, x], dim=1)           # (B, 10, d_model)
        x = x + self.pos_emb                     # positional encoding
        x = self.encoder(x)                      # (B, 10, d_model)
        cls_out = self.norm(x[:, 0])             # (B, d_model)
        return self.cls_head(cls_out).squeeze(-1)  # (B,)


def load_split(name):
    path = os.path.join(MODELS_DIR, f"sector_features_{name}.pt")
    return torch.load(path, weights_only=False)


def train_one(pool_name, epochs, lr, batch, device, patience=8):
    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")
    tr_loader = DataLoader(SectorBagDataset(tr), batch_size=batch, shuffle=True)
    va_loader = DataLoader(SectorBagDataset(va), batch_size=64, shuffle=False)
    te_loader = DataLoader(SectorBagDataset(te), batch_size=64, shuffle=False)

    ys = np.array([r["y"] for r in tr])
    pos = ys.sum(); neg = len(ys) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=device, dtype=torch.float32)

    model = TransformerMIL().to(device)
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
            logit = model(x)
            loss = crit(logit, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * x.size(0)
            pred = (torch.sigmoid(logit) >= 0.5).long()
            correct += (pred == y.long()).sum().item()
            n += x.size(0)
        sched.step()
        tr_acc = correct / n * 100

        model.eval()
        va_pred, va_true = [], []
        with torch.no_grad():
            for x, y in va_loader:
                logit = model(x.to(device))
                va_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
                va_true.extend(y.numpy())
        va_acc = (np.array(va_pred) == np.array(va_true)).mean() * 100
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        print(f"  ep {ep:2d}/{epochs}  loss={tot_loss/n:.4f}  tr_acc={tr_acc:5.1f}%  val_acc={va_acc:5.1f}%  best={best_val_acc:5.1f}%  noimp={no_improve}", flush=True)
        if no_improve >= patience:
            print("  early stop")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    te_pred, te_true = [], []
    with torch.no_grad():
        for x, y in te_loader:
            logit = model(x.to(device))
            te_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
            te_true.extend(y.numpy())
    te_pred = np.array(te_pred); te_true = np.array(te_true)
    acc = (te_pred == te_true).mean() * 100
    kappa = metrics.cohen_kappa_score(te_true, te_pred)
    print(f"\n  [transformer] TEST acc={acc:.2f}%  kappa={kappa:.4f}  (n={len(te_true)})")
    print("  confusion:\n", metrics.confusion_matrix(te_true, te_pred))

    ckpt = os.path.join(MODELS_DIR, "transformer_mil.pt")
    torch.save({"state": model.state_dict(), "val_acc": best_val_acc}, ckpt)
    pred_path = os.path.join(RESULTS_DIR, "transformer_predictions.pt")
    torch.save({"y_true": te_true, "preds": te_pred}, pred_path)
    print(f"  saved {ckpt} and {pred_path}")
    return model, acc, kappa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Device: {device}  pool=transformer")
    train_one("transformer", args.epochs, args.lr, args.batch, device)


if __name__ == "__main__":
    main()
PY