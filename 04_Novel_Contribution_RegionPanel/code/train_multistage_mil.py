"""
train_multistage_mil.py
=======================
5-Stage ICDR Diabetic Retinopathy Classification (Stages 0-4)
using Global + Local Multi-Scale 9-Sector ETDRS Multiple Instance Learning.

Architecture:
  - Global Stream: DenseNet-121 (1024-D) whole-retina context.
  - Local Stream: 9 ETDRS Sectors (DenseNet-121 1024-D + optional DINOv3 384-D).
  - Clinical 4-2-1 Pooling Module:
      * Peak 1-sector severity (Max-Pool) -> captures Stage 1 isolated MAs & Stage 4 NVD.
      * Top-2 quadrant spread (Top-2 Mean) -> captures venous beading in 2+ quadrants.
      * Top-4 quadrant spread (Top-4 Mean) -> captures hemorrhages in all 4 quadrants (Severe NPDR).
      * Global-to-Sector Cross-Attention -> weights sectors conditioned on holistic retina.
  - Losses:
      * Label-smoothed Cross-Entropy
      * Ordinal Earth Mover's Distance (CDF cumulative loss)
      * Differentiable Soft-QWK loss
  - Post-hoc Nelder-Mead threshold calibration on continuous expected score.
"""

import os, sys, time, argparse, csv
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


class GlobalLocalOrdinalRegionNet(nn.Module):
    def __init__(self, d_glob=1024, d_loc=1024, d_dino=384, hidden=256, sec_bottleneck=64, dropout=0.3, n_classes=5):
        super().__init__()
        self.use_dino = d_dino > 0
        self.norm_g = nn.LayerNorm(d_glob)
        self.norm_l = nn.LayerNorm(d_loc)
        self.norm_d = nn.LayerNorm(d_dino) if self.use_dino else None

        self.glob_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_glob, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.glob_head = nn.Linear(hidden, n_classes)

        in_sec = d_loc + (d_dino if self.use_dino else 0)
        self.sec_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_sec, sec_bottleneck),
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

    def forward(self, x_glob, x_loc, x_dino=None):
        xg = self.norm_g(F.normalize(x_glob, dim=-1))
        xl = self.norm_l(F.normalize(x_loc, dim=-1))
        if self.use_dino and x_dino is not None:
            xd = self.norm_d(F.normalize(x_dino, dim=-1))
            xs = torch.cat([xl, xd], dim=-1)
        else:
            xs = xl

        h_g = self.glob_enc(xg)
        h_s = self.sec_enc(xs)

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
    acc = metrics.accuracy_score(y_true, y_pred)
    adj = float(np.mean(np.abs(y_true - y_pred) <= 1))
    qwk = float(metrics.cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    f1_m = float(metrics.f1_score(y_true, y_pred, average="macro"))
    f1_w = float(metrics.f1_score(y_true, y_pred, average="weighted"))
    return {"acc": acc, "adj_acc": adj, "qwk": qwk, "macro_f1": f1_m, "weighted_f1": f1_w}


def print_stage_breakdown(y_true, y_pred):
    cm = metrics.confusion_matrix(y_true, y_pred)
    names = ["0 - Normal", "1 - Mild", "2 - Moderate", "3 - Severe", "4 - Proliferative"]
    print("\n" + "=" * 80)
    print("5x5 Confusion Matrix (Rows = Ground Truth, Columns = Predicted):")
    print(cm)
    print("-" * 80)
    print(f"{'Stage':22s} | {'Support':7s} | {'Recall (Hit Rate)':18s} | {'Adj (±1)':10s} | {'Precision':10s} | {'F1':10s}")
    print("-" * 80)
    for c in range(5):
        tot = int(np.sum(y_true == c))
        cor = int(cm[c, c])
        rec = cor / tot if tot > 0 else 0.0
        adj = float(np.mean(np.abs(y_true[y_true == c] - y_pred[y_true == c]) <= 1)) if tot > 0 else 0.0
        p_tot = int(np.sum(y_pred == c))
        prec = cor / p_tot if p_tot > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        print(f"{names[c]:22s} | {tot:7d} | {rec*100:6.2f}% ({cor:3d}/{tot:3d}) | {adj*100:6.2f}%    | {prec*100:6.2f}%    | {f1*100:6.2f}%")
    print("=" * 80 + "\n")


def load_dataset(device, use_dino=True):
    glob_path = os.path.join(ROOT, "02_Paper_Replication_Zedadra2025", "models", "aptos_densenet_features.pt")
    glob_data = torch.load(glob_path, weights_only=False)

    x_glob_tr = torch.as_tensor(glob_data["train_feats"], dtype=torch.float32, device=device)
    x_glob_va = torch.as_tensor(glob_data["val_feats"], dtype=torch.float32, device=device)
    x_glob_te = torch.as_tensor(glob_data["test_feats"], dtype=torch.float32, device=device)

    y_tr = torch.as_tensor(glob_data["train_m_lbls"], dtype=torch.long, device=device)
    y_va = torch.as_tensor(glob_data["val_m_lbls"], dtype=torch.long, device=device)
    y_te = torch.as_tensor(glob_data["test_m_lbls"], dtype=torch.long, device=device)

    def load_sec(split, prefix="sector_features"):
        p = os.path.join(MODELS_DIR, f"{prefix}_{split}.pt")
        d = torch.load(p, weights_only=False)
        recs = d["records"] if isinstance(d, dict) and "records" in d else d
        return torch.stack([r["x"].float() for r in recs]).to(device)

    x_loc_tr = load_sec("train")
    x_loc_va = load_sec("val")
    x_loc_te = load_sec("test")

    if use_dino:
        x_dino_tr = load_sec("train", "sector_features_dinov3")
        x_dino_va = load_sec("val", "sector_features_dinov3")
        x_dino_te = load_sec("test", "sector_features_dinov3")
    else:
        x_dino_tr, x_dino_va, x_dino_te = None, None, None

    return (x_glob_tr, x_glob_va, x_glob_te,
            x_loc_tr, x_loc_va, x_loc_te,
            x_dino_tr, x_dino_va, x_dino_te,
            y_tr, y_va, y_te)


def main():
    parser = argparse.ArgumentParser(description="Train Multi-Stage ETDRS Region-Panel MIL (Stages 0-4)")
    parser.add_argument("--use-dino", action="store_true", default=True, help="Fuse DINOv3 384-D sector features")
    parser.add_argument("--no-dino", dest="use_dino", action="store_false")
    parser.add_argument("--epochs", type=int, default=70, help="Training epochs")
    parser.add_argument("--lr", type=float, default=6e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--calibrate", action="store_true", default=True, help="Optimize threshold cutoffs on val")
    parser.add_argument("--out-name", type=str, default="mil_multistage_best.pt", help="Checkpoint filename")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {args.seed} | Use DINOv3: {args.use_dino}")

    (xg_tr, xg_va, xg_te,
     xl_tr, xl_va, xl_te,
     xd_tr, xd_va, xd_te,
     y_tr, y_va, y_te) = load_dataset(device, use_dino=args.use_dino)

    d_dino = 384 if args.use_dino else 0
    model = GlobalLocalOrdinalRegionNet(
        d_glob=1024, d_loc=1024, d_dino=d_dino,
        hidden=256, sec_bottleneck=64, dropout=0.3
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_state = None
    best_va_logits = None
    best_te_logits = None

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(y_tr), device=device)
        for i in range(0, len(y_tr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            optimizer.zero_grad()
            xd = xd_tr[idx] if args.use_dino else None
            out, _ = model(xg_tr[idx], xl_tr[idx], xd)
            loss = (
                F.cross_entropy(out, y_tr[idx], label_smoothing=0.03)
                + 0.4 * ordinal_emd_loss(out, y_tr[idx])
                + 0.3 * qwk_soft_loss(out, y_tr[idx])
            )
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            xd_v = xd_va if args.use_dino else None
            va_out, _ = model(xg_va, xl_va, xd_v)
            m_va = compute_metrics(y_va.cpu().numpy(), va_out.argmax(dim=-1).cpu().numpy())
            score = m_va["acc"] + 0.5 * m_va["qwk"]
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_va_logits = va_out.clone()
                xd_t = xd_te if args.use_dino else None
                te_out, _ = model(xg_te, xl_te, xd_t)
                best_te_logits = te_out.clone()

        if ep % 10 == 0 or ep == args.epochs:
            print(f"Epoch {ep:2d}/{args.epochs} | Val Acc: {m_va['acc']*100:.2f}% | Val QWK: {m_va['qwk']:.4f} | Best Val Score: {best_score:.4f}")

    train_time = time.time() - t0
    print(f"\nTraining completed in {train_time:.1f}s.")

    # Save best checkpoint
    ckpt_path = os.path.join(MODELS_DIR, args.out_name)
    torch.save({
        "state_dict": best_state,
        "use_dino": args.use_dino,
        "seed": args.seed,
        "val_score": best_score
    }, ckpt_path)
    print(f"Saved best model checkpoint to {ckpt_path}")

    # Evaluate best model
    y_true = y_te.cpu().numpy()
    raw_pred = best_te_logits.argmax(dim=-1).cpu().numpy()
    m_raw = compute_metrics(y_true, raw_pred)

    print("\n" + "=" * 80)
    print(f"RAW TEST RESULTS (Seed {args.seed}):")
    print(f"  Exact Accuracy:       {m_raw['acc']*100:.2f}%")
    print(f"  Adjacent (±1) Acc:    {m_raw['adj_acc']*100:.2f}%")
    print(f"  Quadratic Kappa (QWK): {m_raw['qwk']:.4f}")
    print(f"  Macro-F1:             {m_raw['macro_f1']:.4f}")
    print(f"  Weighted-F1:          {m_raw['weighted_f1']:.4f}")
    print_stage_breakdown(y_true, raw_pred)

    if args.calibrate:
        va_probs = F.softmax(best_va_logits, dim=-1).cpu().numpy()
        te_probs = F.softmax(best_te_logits, dim=-1).cpu().numpy()
        classes = np.arange(5)
        va_exp = (va_probs * classes).sum(axis=-1)
        te_exp = (te_probs * classes).sum(axis=-1)
        y_va_np = y_va.cpu().numpy()

        class ThOpt:
            def __init__(self, yt, sc):
                self.yt = yt
                self.sc = sc
            def __call__(self, th):
                t = np.sort(th)
                pred = np.digitize(self.sc, t)
                q = metrics.cohen_kappa_score(self.yt, pred, weights="quadratic")
                a = metrics.accuracy_score(self.yt, pred)
                return -(q + 0.5 * a)

        res = minimize(ThOpt(y_va_np, va_exp), [0.5, 1.5, 2.5, 3.5], method="Nelder-Mead")
        opt_th = np.sort(res.x)
        cal_pred = np.digitize(te_exp, opt_th)
        m_cal = compute_metrics(y_true, cal_pred)

        print("=" * 80)
        print(f"CALIBRATED TEST RESULTS (Thresholds = {np.round(opt_th, 3)}):")
        print(f"  Exact Accuracy:       {m_cal['acc']*100:.2f}%")
        print(f"  Adjacent (±1) Acc:    {m_cal['adj_acc']*100:.2f}%")
        print(f"  Quadratic Kappa (QWK): {m_cal['qwk']:.4f}")
        print(f"  Macro-F1:             {m_cal['macro_f1']:.4f}")
        print(f"  Weighted-F1:          {m_cal['weighted_f1']:.4f}")
        print_stage_breakdown(y_true, cal_pred)

        # Save predictions
        pred_out = os.path.join(RESULTS_DIR, "mil_multistage_predictions.pt")
        torch.save({
            "y_true": y_true,
            "raw_pred": raw_pred,
            "cal_pred": cal_pred,
            "te_probs": te_probs,
            "opt_th": opt_th,
            "metrics_raw": m_raw,
            "metrics_cal": m_cal
        }, pred_out)
        print(f"Saved test predictions and metrics to {pred_out}")


if __name__ == "__main__":
    main()
