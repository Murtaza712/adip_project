"""
benchmark_messidor2_optionA.py
==============================
Standalone external validation of Option A (ETDRS 9-Sector GlobalLocalMaxPoolMIL +
ResNet-18 Fovea Locator + Dual-View RGB/Ben Graham + Frozen ImageNet DenseNet-121)
on the Messidor-2 dataset (N = 1,744 adjudicated clinical scans).

Does NOT modify any APTOS/IDRiD files or existing checkpoints.
Saves only:
  - models/messidor2_optionA_features.pt
  - results/messidor2_optionA_results.pt

Evaluates:
  1. Zero-Shot Cross-Dataset Transfer: APTOS-trained Option A Dual -> Messidor-2
  2. In-Domain 5-Fold Stratified CV on Referable DR (diagnosis >= 2)
  3. In-Domain 5-Fold Stratified CV on Any DR (diagnosis >= 1)
"""

import os
import sys
import csv
import time
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import StratifiedKFold
from sklearn import metrics
from scipy.stats import binomtest

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
RESULTS_DIR = os.path.join(PANEL_DIR, "results")
MESSIDOR_DIR = os.path.join(ROOT_DIR, "02_Paper_Replication_Zedadra2025", "dataset", "messidor2")

sys.path.insert(0, CODE_DIR)
from etdrs_grid import _get_learned_locator
from run_optionA_highres import (
    GlobalLocalMaxPoolMIL,
    fov_tight_square,
    ben_graham_normalize,
    extract_masked_crops_from_square,
    img_to_norm_tensor,
    MEAN,
    STD,
)


class MessidorSquareDataset(Dataset):
    def __init__(self, rows, img_dir, target_side=512):
        self.rows = rows
        self.img_dir = img_dir
        self.target_side = target_side

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        p = os.path.join(self.img_dir, r["id_code"])
        img = cv2.imread(p)
        sq = fov_tight_square(img, target_side=self.target_side)
        rgb_256 = cv2.cvtColor(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_256 = (rgb_256 - MEAN) / STD
        loc_t = torch.from_numpy(rgb_256).permute(2, 0, 1)
        return sq, loc_t, idx


@torch.no_grad()
def extract_or_load_messidor2(device, *, out_path=None, locator_path=None, rebuild=False):
    out_path = out_path or os.path.join(MODELS_DIR, "messidor2_optionA_features.pt")
    if not rebuild and os.path.exists(out_path):
        print(f"Loading cached {out_path}")
        return torch.load(out_path, weights_only=False, map_location="cpu")

    rows = list(csv.DictReader(open(os.path.join(MESSIDOR_DIR, "messidor_data.csv"))))
    img_dir = os.path.join(MESSIDOR_DIR, "images")
    N = len(rows)
    target_side = 512

    locator_options = {"ckpt_path": os.fspath(locator_path)} if locator_path is not None else {}
    loc_net, _, _ = _get_learned_locator(device=device, **locator_options)
    assert loc_net is not None, "Missing models/fovea_disc_locator.pt!"
    densenet = models.densenet121(weights="IMAGENET1K_V1").features.eval().to(device)
    for p in densenet.parameters():
        p.requires_grad = False

    loader = DataLoader(MessidorSquareDataset(rows, img_dir, target_side=target_side), batch_size=8, num_workers=4, shuffle=False)
    rgb_sec = torch.zeros(N, 9, 1024, dtype=torch.float16)
    rgb_glob = torch.zeros(N, 1024, dtype=torch.float16)
    bg_sec = torch.zeros(N, 9, 1024, dtype=torch.float16)
    bg_glob = torch.zeros(N, 1024, dtype=torch.float16)

    print(f"Extracting Option A Dual features on Messidor-2 (N={N})...")
    t0 = time.time()
    done = 0
    for sq_batch, loc_batch, idxs in loader:
        B = loc_batch.shape[0]
        loc_in = loc_batch.to(device)
        loc_flip = torch.flip(loc_in, dims=[-1])
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            p1 = loc_net(loc_in).float().cpu().numpy()
            p2 = loc_net(loc_flip).float().cpu().numpy()
        fx_n = 0.5 * (p1[:, 0] + (1.0 - p2[:, 0]))
        fy_n = 0.5 * (p1[:, 1] + p2[:, 1])

        rgb_tensors, bg_tensors = [], []
        sq_np = sq_batch.numpy()
        for b in range(B):
            sq_b = sq_np[b]
            fovea_xy = (float(fx_n[b] * target_side), float(fy_n[b] * target_side))
            r_crops, r_glob = extract_masked_crops_from_square(sq_b, fovea_xy, out_size=224)
            bg_sq = ben_graham_normalize(sq_b)
            b_crops, b_glob = extract_masked_crops_from_square(bg_sq, fovea_xy, out_size=224)
            for c in r_crops + [r_glob]:
                rgb_tensors.append(img_to_norm_tensor(c))
            for c in b_crops + [b_glob]:
                bg_tensors.append(img_to_norm_tensor(c))

        x_rgb = torch.stack(rgb_tensors).to(device)
        x_bg = torch.stack(bg_tensors).to(device)
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            f_rgb = F.adaptive_avg_pool2d(densenet(x_rgb), (1, 1)).flatten(1).view(B, 10, 1024).half().cpu()
            f_bg = F.adaptive_avg_pool2d(densenet(x_bg), (1, 1)).flatten(1).view(B, 10, 1024).half().cpu()

        rgb_sec[idxs] = f_rgb[:, :9, :]
        rgb_glob[idxs] = f_rgb[:, 9, :]
        bg_sec[idxs] = f_bg[:, :9, :]
        bg_glob[idxs] = f_bg[:, 9, :]

        done += B
        if done % 300 < 8 or done == N:
            print(f"  [Messidor-2] {done}/{N} ({done / max(time.time() - t0, 1e-6):.1f} img/s)", flush=True)

    data = {
        "rgb_sec": rgb_sec,
        "rgb_glob": rgb_glob,
        "bg_sec": bg_sec,
        "bg_glob": bg_glob,
        "ids": [r["id_code"] for r in rows],
        "stage": torch.tensor([int(r["diagnosis"]) for r in rows], dtype=torch.long),
        "dme": torch.tensor([int(r["adjudicated_dme"]) for r in rows], dtype=torch.long),
    }
    torch.save(data, out_path)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")
    return data


class GlobalOnlyMLP(nn.Module):
    def __init__(self, d_glob=1024, hidden=256, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_glob),
            nn.Dropout(dropout),
            nn.Linear(d_glob, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_sec, x_glob):
        return self.net(x_glob).squeeze(-1), None


def eval_zeroshot_aptos_to_messidor2(D, device, *, checkpoint_path=None, predictions=None):
    print("Zero-shot evaluation: trained on APTOS, tested on Messidor-2.")
    checkpoint_path = checkpoint_path or os.path.join(MODELS_DIR, "optionA_dual_highres_5seed.pt")
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    xs = torch.cat([D["rgb_sec"].float(), D["bg_sec"].float()], dim=-1).to(device)
    xg = torch.cat([D["rgb_glob"].float(), D["bg_glob"].float()], dim=-1).to(device)
    stage = D["stage"].numpy()

    probs_list = []
    for st in ckpt["states"]:
        m = GlobalLocalMaxPoolMIL(2048, 2048).to(device)
        m.load_state_dict(st)
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(xs, xg)[0]).cpu().numpy()
        probs_list.append(p)
    p_ens = np.mean(probs_list, axis=0)
    if predictions is not None:
        predictions.update(ids=D["ids"], stage=stage, probabilities=p_ens)

    out = {}
    for label_name, y_bin in [("Any DR (stage >= 1)", (stage >= 1).astype(int)), ("Referable DR (stage >= 2)", (stage >= 2).astype(int))]:
        auc = metrics.roc_auc_score(y_bin, p_ens)
        pred = (p_ens >= 0.5).astype(int)
        acc = (pred == y_bin).mean() * 100.0
        kap = metrics.cohen_kappa_score(y_bin, pred)
        tn, fp, fn, tp = metrics.confusion_matrix(y_bin, pred).ravel()
        sens = tp / (tp + fn) * 100.0
        spec = tn / (tn + fp) * 100.0
        print(f"  [{label_name:25s}]  AUROC={auc:.4f} | Acc={acc:5.2f}% | Sens={sens:5.2f}% | Spec={spec:5.2f}% | κ={kap:.4f}")
        out[label_name] = {"auroc": auc, "acc": acc, "sens": sens, "spec": spec, "kappa": kap}
    return out


def run_5fold_cv(name, model_cls, xs, xg, y, stage, device, seeds=(7, 13, 21), epochs=40):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y))
    fold_accs, fold_aucs = [], []

    for fold, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(y)), stage), 1):
        # Stratified 10% validation split inside training fold
        n_va = max(1, len(tr_i) // 10)
        va_i, tr_sub = tr_i[:n_va], tr_i[n_va:]

        xs_tr, xg_tr = xs[tr_sub].to(device), xg[tr_sub].to(device)
        y_tr = torch.tensor(y[tr_sub], dtype=torch.float32, device=device)
        xs_va, xg_va, y_va = xs[va_i].to(device), xg[va_i].to(device), y[va_i]
        xs_te, xg_te = xs[te_i].to(device), xg[te_i].to(device)

        pos = float(y_tr.sum().item())
        neg = len(y_tr) - pos
        pw = torch.tensor(neg / max(pos, 1.0), device=device, dtype=torch.float32)

        fold_p = []
        for sd in seeds:
            random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
            if model_cls is GlobalOnlyMLP:
                m = GlobalOnlyMLP(xg.shape[-1]).to(device)
            else:
                m = GlobalLocalMaxPoolMIL(xs.shape[-1], xg.shape[-1]).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            crit = nn.BCEWithLogitsLoss(pos_weight=pw)

            best, best_st = (-1.0, 99.0), None
            for ep in range(epochs):
                m.train()
                perm = torch.randperm(len(y_tr), device=device)
                for i in range(0, len(y_tr), 64):
                    b = perm[i:i + 64]
                    opt.zero_grad()
                    l, _ = m(xs_tr[b], xg_tr[b])
                    crit(l, y_tr[b]).backward()
                    opt.step()
                sch.step()

                m.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(m(xs_va, xg_va)[0]).cpu().numpy()
                vauc = float(metrics.roc_auc_score(y_va, pv))
                vloss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(y_va, dtype=torch.float32)).item())
                if (vauc, -vloss) > (best[0], -best[1]):
                    best = (vauc, vloss)
                    best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}

            m.load_state_dict(best_st)
            m.eval()
            with torch.no_grad():
                fold_p.append(torch.sigmoid(m(xs_te, xg_te)[0]).cpu().numpy())

        p_te = np.mean(fold_p, axis=0)
        oof_probs[te_i] = p_te
        fold_accs.append(float(((p_te >= 0.5) == y[te_i]).mean() * 100.0))
        fold_aucs.append(float(metrics.roc_auc_score(y[te_i], p_te)))

    oof_pred = (oof_probs >= 0.5).astype(int)
    oof_acc = float((oof_pred == y).mean() * 100.0)
    oof_auc = float(metrics.roc_auc_score(y, oof_probs))
    oof_kap = float(metrics.cohen_kappa_score(y, oof_pred))
    tn, fp, fn, tp = metrics.confusion_matrix(y, oof_pred).ravel()
    sens = tp / (tp + fn) * 100.0
    spec = tn / (tn + fp) * 100.0
    errs = int((oof_pred != y).sum())

    print(
        f"  {name:32s} | Acc={oof_acc:5.2f}% ({np.mean(fold_accs):.2f}±{np.std(fold_accs):.2f}%) | "
        f"AUROC={oof_auc:.4f} | κ={oof_kap:.4f} | Sens={sens:5.1f}% Spec={spec:5.1f}% | errs={errs:3d}/1744",
        flush=True,
    )
    return {
        "oof_probs": oof_probs, "oof_pred": oof_pred, "acc": oof_acc, "auroc": oof_auc,
        "kappa": oof_kap, "sens": sens, "spec": spec, "fold_accs": fold_accs, "fold_aucs": fold_aucs, "errs": errs,
    }


def compare_task(task_title, y_bin, stage, D, device):
    print(f"Five-fold stratified cross-validation on Messidor-2 (N=1,744): {task_title}")
    rgb_s, rgb_g = D["rgb_sec"].float(), D["rgb_glob"].float()
    bg_s, bg_g = D["bg_sec"].float(), D["bg_glob"].float()
    dual_s = torch.cat([rgb_s, bg_s], dim=-1)
    dual_g = torch.cat([rgb_g, bg_g], dim=-1)

    r_cnn_rgb = run_5fold_cv("Standalone Global CNN (RGB)", GlobalOnlyMLP, rgb_s, rgb_g, y_bin, stage, device)
    r_cnn_dual = run_5fold_cv("Standalone Global CNN (RGB+BG)", GlobalOnlyMLP, dual_s, dual_g, y_bin, stage, device)
    r_opt_rgb = run_5fold_cv("Option A ETDRS (RGB)", GlobalLocalMaxPoolMIL, rgb_s, rgb_g, y_bin, stage, device)
    r_opt_bg = run_5fold_cv("Option A ETDRS (Ben Graham)", GlobalLocalMaxPoolMIL, bg_s, bg_g, y_bin, stage, device)
    r_opt_dual = run_5fold_cv("Option A ETDRS Dual (RGB+BG)", GlobalLocalMaxPoolMIL, dual_s, dual_g, y_bin, stage, device)

    # McNemar exact test: Option A Dual vs Standalone Global CNN (RGB)
    p_cnn = r_cnn_rgb["oof_pred"]
    p_opt = r_opt_dual["oof_pred"]
    b = int(((p_cnn == y_bin) & (p_opt != y_bin)).sum())
    c = int(((p_cnn != y_bin) & (p_opt == y_bin)).sum())
    pval = binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    folds_won = sum(1 for f1, f2 in zip(r_opt_dual["fold_accs"], r_cnn_rgb["fold_accs"]) if f1 > f2)
    print(f"  >> Option A Dual vs Standalone CNN (RGB): wins {folds_won}/5 folds | CNN-wrong/OptA-right={c}, CNN-right/OptA-wrong={b} | McNemar p={pval:.4f}")

    # Also compare vs Standalone Global CNN (Dual RGB+BG) to isolate pure ETDRS sector contribution!
    p_cnn_d = r_cnn_dual["oof_pred"]
    b2 = int(((p_cnn_d == y_bin) & (p_opt != y_bin)).sum())
    c2 = int(((p_cnn_d != y_bin) & (p_opt == y_bin)).sum())
    pval2 = binomtest(b2, b2 + c2, 0.5).pvalue if (b2 + c2) > 0 else 1.0
    print(f"  >> Option A Dual vs Global CNN (RGB+BG):  CNN-wrong/OptA-right={c2}, CNN-right/OptA-wrong={b2} | McNemar p={pval2:.4f} (isolates pure ETDRS sector gain)")

    return {
        "cnn_rgb": r_cnn_rgb, "cnn_dual": r_cnn_dual,
        "opt_rgb": r_opt_rgb, "opt_bg": r_opt_bg, "opt_dual": r_opt_dual,
        "mcnemar_vs_cnn_rgb": pval, "mcnemar_vs_cnn_dual": pval2,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    D = extract_or_load_messidor2(device)
    stage = D["stage"].numpy()

    zs = eval_zeroshot_aptos_to_messidor2(D, device)
    res_ref = compare_task("Referable DR (stage >= 2, standard Messidor-2 benchmark)", (stage >= 2).astype(int), stage, D, device)
    res_any = compare_task("Any DR (stage >= 1, matching APTOS binary split)", (stage >= 1).astype(int), stage, D, device)

    out_path = os.path.join(RESULTS_DIR, "messidor2_optionA_results.pt")
    torch.save({"zeroshot": zs, "referable_dr": res_ref, "any_dr": res_any}, out_path)
    print(f"\nSaved Messidor-2 results to {out_path}")


if __name__ == "__main__":
    main()
