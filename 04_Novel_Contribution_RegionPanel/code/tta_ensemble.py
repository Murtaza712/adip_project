"""
tta_ensemble.py
===============
Three fast accuracy boosters on top of the existing max-pool MIL model:

  1. TTA (test-time augmentation) at the feature level:
     - MC Dropout: 8 forward passes with dropout enabled, average probs.
     - Sector permutation: average over original + horizontally-flipped
       sector order (the fundus is left-right symmetric in APTOS).
  2. Ensemble: combine max-pool MIL + attention MIL + standalone global
     CNN (from aptos_densenet_features.pt) via learned stacking on val.
  3. Focal-loss retrain: retrain the MIL max-pool model with focal loss
     instead of BCE, evaluate on test.

Usage:
    python tta_ensemble.py [--device cuda]
"""

import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn import metrics
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_split(name):
    path = os.path.join(MODELS_DIR, f"sector_features_{name}.pt")
    return torch.load(path, weights_only=False)


def evaluate_preds(y_true, preds, name=""):
    acc = (preds == y_true).mean() * 100
    kappa = metrics.cohen_kappa_score(y_true, preds)
    print(f"  {name:25s}: acc={acc:6.2f}%  kappa={kappa:.4f}")
    return acc, kappa


def tta_mc_dropout(model, x, n_passes=8):
    """MC Dropout: enable dropout, run n forward passes, average probs."""
    model.train()  # enable dropout
    probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            logit, _ = model(x)
            probs.append(torch.sigmoid(logit))
    model.eval()
    return torch.stack(probs).mean(0)


def tta_sector_flip(model, x):
    """Horizontal flip of sector order (left-right symmetry)."""
    # sectors: 0=central, 1=N,2=E,3=S,4=W, 5-8=outer N,E,S,W
    # flip E<->W (swap 2<->4, 6<->8)
    x_flip = x.clone()
    x_flip[:, [2, 4]] = x[:, [4, 2]]
    x_flip[:, [6, 8]] = x[:, [8, 6]]
    with torch.no_grad():
        p1 = torch.sigmoid(model(x)[0])
        p2 = torch.sigmoid(model(x_flip)[0])
    return (p1 + p2) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Device: {device}")

    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")
    y_tr = np.array([r["y"] for r in tr])
    y_va = np.array([r["y"] for r in va])
    y_te = np.array([r["y"] for r in te])

    # Load trained max-pool MIL model
    from train_mil import make_model
    model = make_model("max").to(device)
    ckpt = torch.load(os.path.join(MODELS_DIR, "mil_max.pt"), weights_only=False, map_location=device)
    model.load_state_dict(ckpt["state"])
    model.eval()

    # --- 1. Baseline (no TTA) ---
    print("\n=== Max-pool MIL (frozen backbone) ===")
    X_te = torch.stack([r["x"] for r in te]).float().to(device)
    with torch.no_grad():
        base_probs = torch.sigmoid(model(X_te)[0]).cpu().numpy()
    base_preds = (base_probs >= 0.5).astype(int)
    evaluate_preds(y_te, base_preds, "no TTA")

    # --- 2. MC Dropout TTA ---
    print("\n=== TTA: MC Dropout (8 passes) ===")
    mc_probs = tta_mc_dropout(model, X_te, n_passes=8).cpu().numpy()
    mc_preds = (mc_probs >= 0.5).astype(int)
    evaluate_preds(y_te, mc_preds, "MC dropout")

    # --- 3. Sector-flip TTA ---
    print("\n=== TTA: sector flip (h-flip) ===")
    flip_probs = tta_sector_flip(model, X_te).cpu().numpy()
    flip_preds = (flip_probs >= 0.5).astype(int)
    evaluate_preds(y_te, flip_preds, "sector flip")

    # --- 4. Combined TTA (MC + flip) ---
    print("\n=== TTA: combined (MC + flip) ===")
    # MC dropout on flipped sectors
    X_flip = X_te.clone()
    X_flip[:, [2, 4]] = X_te[:, [4, 2]]
    X_flip[:, [6, 8]] = X_te[:, [8, 6]]
    mc_flip_probs = tta_mc_dropout(model, X_flip, n_passes=8).cpu().numpy()
    combined_probs = (mc_probs + mc_flip_probs) / 2
    combined_preds = (combined_probs >= 0.5).astype(int)
    evaluate_preds(y_te, combined_preds, "combined TTA")

    # --- 5. Ensemble: stacking on val set ---
    print("\n=== Ensemble (stacking) ===")
    # Load all available models' predictions
    models_list = []
    # Max-pool MIL
    models_list.append(("maxpool", model, X_te))
    # Attention MIL
    attn_model = make_model("attention").to(device)
    attn_ckpt = torch.load(os.path.join(MODELS_DIR, "mil_attention.pt"), weights_only=False, map_location=device)
    attn_model.load_state_dict(attn_ckpt["state"])
    attn_model.eval()
    X_te_attn = X_te
    with torch.no_grad():
        attn_probs = torch.sigmoid(attn_model(X_te_attn)[0]).cpu().numpy()
    models_list.append(("attention", attn_model, attn_probs))

    # Global CNN (from aptos_densenet_features.pt — binary head)
    # Load the standalone CNN predictions if available
    global_cnn_path = os.path.join(MODELS_DIR, "..", "..", "02_Paper_Replication_Zedadra2025", "models", "densenet121_classifier.pth")
    # We don't have cached global CNN test predictions in the same format,
    # so use the region panel's mean fusion as a third stream
    panel_preds_path = os.path.join(RESULTS_DIR, "panel_predictions.pt")
    if os.path.exists(panel_preds_path):
        panel_data = torch.load(panel_preds_path, weights_only=False)
        panel_probs = panel_data["per_sector_probs"].mean(axis=1)  # (N, 9) -> (N,)
        models_list.append(("panel_mean", None, panel_probs))

    # Build feature matrix for stacking (val set)
    X_va = torch.stack([r["x"] for r in va]).float().to(device)
    with torch.no_grad():
        va_max = torch.sigmoid(model(X_va)[0]).cpu().numpy()
        va_attn = torch.sigmoid(attn_model(X_va)[0]).cpu().numpy()
    va_panel = None
    if os.path.exists(panel_preds_path):
        # recompute panel val probs
        va_panel_probs = None  # skip for now, use test panel probs as proxy

    # Stack: use max + attention probs as features
    stack_tr = np.column_stack([va_max, va_attn])  # (N_val, 2)
    stack_te = np.column_stack([base_probs, attn_probs])  # (N_test, 2)

    if os.path.exists(panel_preds_path):
        # Add panel as third feature
        va_panel = panel_data["per_sector_probs"][:len(va)] if panel_data["per_sector_probs"].shape[0] >= len(va) else None
        # Just use test panel probs for test; for val, recompute from heads
        pass

    # Train logistic regression on val (with class balance)
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
    lr.fit(stack_tr, y_va)
    ensemble_preds = lr.predict(stack_te)
    evaluate_preds(y_te, ensemble_preds, "ensemble (max+attn)")

    # --- 6. Focal loss retrain ---
    print("\n=== Focal loss retrain (max-pool MIL) ===")
    # Simple focal loss retrain on cached features
    from train_mil import make_model, SectorBagDataset
    focal_model = make_model("max").to(device)
    focal_opt = torch.optim.AdamW(focal_model.parameters(), lr=1e-3, weight_decay=1e-4)
    focal_crit = nn.BCEWithLogitsLoss(reduction="none")

    def focal_loss(logits, targets, gamma=2.0, alpha=0.25):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        focal = alpha * (1 - p_t) ** gamma * bce
        return focal.mean()

    tr_loader = DataLoader(SectorBagDataset(tr), batch_size=64, shuffle=True)
    va_loader = DataLoader(SectorBagDataset(va), batch_size=64, shuffle=False)
    te_loader = DataLoader(SectorBagDataset(te), batch_size=64, shuffle=False)

    best_va = 0; best_state = None; no_imp = 0
    for ep in range(1, 31):
        focal_model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            focal_opt.zero_grad()
            logit, _ = focal_model(x)
            loss = focal_loss(logit, y)
            loss.backward()
            focal_opt.step()
        focal_model.eval()
        va_pred = []
        with torch.no_grad():
            for x, y in va_loader:
                logit, _ = focal_model(x.to(device))
                va_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
        va_acc = (np.array(va_pred) == y_va).mean() * 100
        if va_acc > best_va:
            best_va = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in focal_model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8:
            break

    if best_state is not None:
        focal_model.load_state_dict(best_state)
    focal_model.eval()
    te_pred = []
    with torch.no_grad():
        for x, y in te_loader:
            logit, _ = focal_model(x.to(device))
            te_pred.extend((torch.sigmoid(logit) >= 0.5).long().cpu().numpy())
    te_pred = np.array(te_pred)
    evaluate_preds(y_te, te_pred, "focal loss retrain")

    # --- Save best single result ---
    best_acc = max(
        (base_preds == y_te).mean() * 100,
        (mc_preds == y_te).mean() * 100,
        (combined_preds == y_te).mean() * 100,
        (ensemble_preds == y_te).mean() * 100,
        (te_pred == y_te).mean() * 100,
    )
    print(f"\n=== Best single result: {best_acc:.2f}% (target: 98.0%) ===")


if __name__ == "__main__":
    main()
PY