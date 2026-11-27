"""
benchmark_odir5k_optionA.py
===========================
Standalone external validation of Option A (ETDRS 9-Sector GlobalLocalMaxPoolMIL +
ResNet-18 Fovea Locator + Dual-View RGB/Ben Graham + Frozen ImageNet DenseNet-121)
on the ODIR-5K native high-resolution dataset (N = 3,701 scans).

Does NOT modify any APTOS, IDRiD, or Messidor-2 files or existing checkpoints.
Saves only:
  - models/odir5k_optionA_features.pt
  - results/odir5k_optionA_results.pt

Evaluates:
  1. Zero-Shot Cross-Dataset Transfer: APTOS-trained Option A Dual -> ODIR-5K Test (N=741)
  2. Official Fixed Split (2664/296/741, 5 seeds) on Any DR (>=1) and Referable DR (>=2)
  3. Full 5-Fold Stratified CV across ALL 3,701 scans on Any DR (>=1) and Referable DR (>=2)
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
ODIR_SPLITS_DIR = os.path.join(ROOT_DIR, "05_ODIR5K_HighRes_RegionPanel", "models")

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
from benchmark_messidor2_optionA import GlobalOnlyMLP, run_5fold_cv


class OdirSquareDataset(Dataset):
    def __init__(self, rows, target_side=768):
        self.rows = rows
        self.target_side = target_side

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = cv2.imread(r["filepath"])
        sq = fov_tight_square(img, target_side=self.target_side)
        rgb_256 = cv2.cvtColor(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_256 = (rgb_256 - MEAN) / STD
        loc_t = torch.from_numpy(rgb_256).permute(2, 0, 1)
        return sq, loc_t, idx


@torch.no_grad()
def extract_or_load_odir5k(device):
    out_path = os.path.join(MODELS_DIR, "odir5k_optionA_features.pt")
    if os.path.exists(out_path):
        print(f"Loading cached {out_path}")
        return torch.load(out_path, weights_only=False, map_location="cpu")

    loc_net, _, _ = _get_learned_locator(device=device)
    assert loc_net is not None, "Missing models/fovea_disc_locator.pt!"
    densenet = models.densenet121(weights="IMAGENET1K_V1").features.eval().to(device)
    for p in densenet.parameters():
        p.requires_grad = False

    target_side = 768
    data = {}
    for split in ["val", "test", "train"]:
        rows = list(csv.DictReader(open(os.path.join(ODIR_SPLITS_DIR, f"odir_{split}_split.csv"))))
        N = len(rows)
        loader = DataLoader(OdirSquareDataset(rows, target_side=target_side), batch_size=8, num_workers=4, shuffle=False)

        rgb_sec = torch.zeros(N, 9, 1024, dtype=torch.float16)
        rgb_glob = torch.zeros(N, 1024, dtype=torch.float16)
        bg_sec = torch.zeros(N, 9, 1024, dtype=torch.float16)
        bg_glob = torch.zeros(N, 1024, dtype=torch.float16)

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
                print(f"  [ODIR-5K / {split}] {done}/{N} ({done / max(time.time() - t0, 1e-6):.1f} img/s)", flush=True)

        data[split] = {
            "rgb_sec": rgb_sec,
            "rgb_glob": rgb_glob,
            "bg_sec": bg_sec,
            "bg_glob": bg_glob,
            "filenames": [r["filename"] for r in rows],
            "stage": torch.tensor([int(r["stage"]) for r in rows], dtype=torch.long),
        }
        print(f"[ODIR-5K / {split}] cached in {time.time() - t0:.1f}s", flush=True)

    torch.save(data, out_path)
    print(f"Saved {out_path}")
    return data


def eval_zeroshot_aptos_to_odir(D, device):
    print("\n" + "=" * 92)
    print("PART 1: ZERO-SHOT CROSS-DATASET TRANSFER (Trained ONLY on APTOS -> ODIR-5K Test, N=741)")
    print("=" * 92)
    ckpt = torch.load(os.path.join(MODELS_DIR, "optionA_dual_highres_5seed.pt"), weights_only=False, map_location="cpu")
    te = D["test"]
    xs = torch.cat([te["rgb_sec"].float(), te["bg_sec"].float()], dim=-1).to(device)
    xg = torch.cat([te["rgb_glob"].float(), te["bg_glob"].float()], dim=-1).to(device)
    stage = te["stage"].numpy()

    probs_list = []
    for st in ckpt["states"]:
        m = GlobalLocalMaxPoolMIL(2048, 2048).to(device)
        m.load_state_dict(st)
        m.eval()
        with torch.no_grad():
            probs_list.append(torch.sigmoid(m(xs, xg)[0]).cpu().numpy())
    p_ens = np.mean(probs_list, axis=0)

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


def eval_fixed_split(task_title, stage_thresh, D, device, seeds=(7, 13, 21, 42, 99), epochs=40):
    print("\n" + "=" * 112)
    print(f"PART 2: ODIR-5K FIXED SPLIT (2664/296/741, 5 Seeds): {task_title}")
    print("=" * 112)
    tr, va, te = D["train"], D["val"], D["test"]
    y_tr_np = (tr["stage"].numpy() >= stage_thresh).astype(int)
    y_va_np = (va["stage"].numpy() >= stage_thresh).astype(int)
    y_te_np = (te["stage"].numpy() >= stage_thresh).astype(int)

    configs = [
        ("Standalone Global CNN (RGB)", GlobalOnlyMLP, "rgb"),
        ("Standalone Global CNN (RGB+BG)", GlobalOnlyMLP, "dual"),
        ("Option A ETDRS (RGB)", GlobalLocalMaxPoolMIL, "rgb"),
        ("Option A ETDRS (Ben Graham)", GlobalLocalMaxPoolMIL, "bg"),
        ("Option A ETDRS Dual (RGB+BG)", GlobalLocalMaxPoolMIL, "dual"),
    ]

    def get_feats(sp_d, mode):
        if mode == "rgb":
            return sp_d["rgb_sec"].float(), sp_d["rgb_glob"].float()
        if mode == "bg":
            return sp_d["bg_sec"].float(), sp_d["bg_glob"].float()
        return (
            torch.cat([sp_d["rgb_sec"].float(), sp_d["bg_sec"].float()], dim=-1),
            torch.cat([sp_d["rgb_glob"].float(), sp_d["bg_glob"].float()], dim=-1),
        )

    results = {}
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32, device=device)
    pw = torch.tensor((len(y_tr_np) - y_tr_np.sum()) / max(y_tr_np.sum(), 1), device=device, dtype=torch.float32)

    for name, cls, mode in configs:
        xs_tr, xg_tr = [t.to(device) for t in get_feats(tr, mode)]
        xs_va, xg_va = [t.to(device) for t in get_feats(va, mode)]
        xs_te, xg_te = [t.to(device) for t in get_feats(te, mode)]

        te_probs, accs, aucs = [], [], []
        for sd in seeds:
            random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
            m = GlobalOnlyMLP(xg_tr.shape[-1]).to(device) if cls is GlobalOnlyMLP else GlobalLocalMaxPoolMIL(xs_tr.shape[-1], xg_tr.shape[-1]).to(device)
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
                vauc = float(metrics.roc_auc_score(y_va_np, pv))
                vloss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(y_va_np, dtype=torch.float32)).item())
                if (vauc, -vloss) > (best[0], -best[1]):
                    best = (vauc, vloss)
                    best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_st)
            m.eval()
            with torch.no_grad():
                pt = torch.sigmoid(m(xs_te, xg_te)[0]).cpu().numpy()
            te_probs.append(pt)
            accs.append(float(((pt >= 0.5) == y_te_np).mean() * 100.0))
            aucs.append(float(metrics.roc_auc_score(y_te_np, pt)))

        ens = np.mean(te_probs, axis=0)
        pred = (ens >= 0.5).astype(int)
        acc = float((pred == y_te_np).mean() * 100.0)
        auc = float(metrics.roc_auc_score(y_te_np, ens))
        kap = float(metrics.cohen_kappa_score(y_te_np, pred))
        tn, fp, fn, tp = metrics.confusion_matrix(y_te_np, pred).ravel()
        print(
            f"  {name:32s} | mean={np.mean(accs):.2f}±{np.std(accs):.2f}% | ens={acc:5.2f}% | "
            f"AUROC={auc:.4f} | κ={kap:.4f} | Sens={tp/(tp+fn)*100:5.1f}% Spec={tn/(tn+fp)*100:5.1f}% | errs={int((pred!=y_te_np).sum()):3d}/741",
            flush=True,
        )
        results[name] = {"ens_probs": ens, "pred": pred, "acc": acc, "auroc": auc, "kappa": kap, "accs": accs}

    p_cnn = results["Standalone Global CNN (RGB)"]["pred"]
    p_cnn_d = results["Standalone Global CNN (RGB+BG)"]["pred"]
    p_opt = results["Option A ETDRS Dual (RGB+BG)"]["pred"]
    b1, c1 = int(((p_cnn == y_te_np) & (p_opt != y_te_np)).sum()), int(((p_cnn != y_te_np) & (p_opt == y_te_np)).sum())
    b2, c2 = int(((p_cnn_d == y_te_np) & (p_opt != y_te_np)).sum()), int(((p_cnn_d != y_te_np) & (p_opt == y_te_np)).sum())
    print(f"  >> Fixed-Split McNemar vs CNN (RGB):    fixed={c1}, regressed={b1}, p={binomtest(b1, b1+c1, 0.5).pvalue if b1+c1>0 else 1.0:.4f}")
    print(f"  >> Fixed-Split McNemar vs CNN (RGB+BG): fixed={c2}, regressed={b2}, p={binomtest(b2, b2+c2, 0.5).pvalue if b2+c2>0 else 1.0:.4f}")
    return results


def eval_5fold_all_odir(task_title, stage_thresh, D, device):
    print("\n" + "=" * 112)
    print(f"PART 3: FULL 5-FOLD STRATIFIED CV ON ODIR-5K (ALL N=3,701 SCANS): {task_title}")
    print("=" * 112)
    rgb_s = torch.cat([D[s]["rgb_sec"].float() for s in ["train", "val", "test"]])
    rgb_g = torch.cat([D[s]["rgb_glob"].float() for s in ["train", "val", "test"]])
    bg_s = torch.cat([D[s]["bg_sec"].float() for s in ["train", "val", "test"]])
    bg_g = torch.cat([D[s]["bg_glob"].float() for s in ["train", "val", "test"]])
    dual_s = torch.cat([rgb_s, bg_s], dim=-1)
    dual_g = torch.cat([rgb_g, bg_g], dim=-1)
    stage = torch.cat([D[s]["stage"] for s in ["train", "val", "test"]]).numpy()
    y_bin = (stage >= stage_thresh).astype(int)

    r_cnn_rgb = run_5fold_cv("Standalone Global CNN (RGB)", GlobalOnlyMLP, rgb_s, rgb_g, y_bin, stage, device)
    r_cnn_dual = run_5fold_cv("Standalone Global CNN (RGB+BG)", GlobalOnlyMLP, dual_s, dual_g, y_bin, stage, device)
    r_opt_rgb = run_5fold_cv("Option A ETDRS (RGB)", GlobalLocalMaxPoolMIL, rgb_s, rgb_g, y_bin, stage, device)
    r_opt_bg = run_5fold_cv("Option A ETDRS (Ben Graham)", GlobalLocalMaxPoolMIL, bg_s, bg_g, y_bin, stage, device)
    r_opt_dual = run_5fold_cv("Option A ETDRS Dual (RGB+BG)", GlobalLocalMaxPoolMIL, dual_s, dual_g, y_bin, stage, device)

    p_cnn = r_cnn_rgb["oof_pred"]
    p_cnn_d = r_cnn_dual["oof_pred"]
    p_opt = r_opt_dual["oof_pred"]
    b1, c1 = int(((p_cnn == y_bin) & (p_opt != y_bin)).sum()), int(((p_cnn != y_bin) & (p_opt == y_bin)).sum())
    b2, c2 = int(((p_cnn_d == y_bin) & (p_opt != y_bin)).sum()), int(((p_cnn_d != y_bin) & (p_opt == y_bin)).sum())
    p1 = binomtest(b1, b1 + c1, 0.5).pvalue if (b1 + c1) > 0 else 1.0
    p2 = binomtest(b2, b2 + c2, 0.5).pvalue if (b2 + c2) > 0 else 1.0
    fw1 = sum(1 for a, b in zip(r_opt_dual["fold_accs"], r_cnn_rgb["fold_accs"]) if a > b)
    fw2 = sum(1 for a, b in zip(r_opt_dual["fold_accs"], r_cnn_dual["fold_accs"]) if a > b)
    print(f"  >> 5-Fold vs CNN (RGB):    wins {fw1}/5 folds | fixed={c1}, regressed={b1} | McNemar p={p1:.4f}")
    print(f"  >> 5-Fold vs CNN (RGB+BG): wins {fw2}/5 folds | fixed={c2}, regressed={b2} | McNemar p={p2:.4f} (isolates pure ETDRS gain)")
    return {"cnn_rgb": r_cnn_rgb, "cnn_dual": r_cnn_dual, "opt_rgb": r_opt_rgb, "opt_bg": r_opt_bg, "opt_dual": r_opt_dual, "p_vs_rgb": p1, "p_vs_dual": p2}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    D = extract_or_load_odir5k(device)

    zs = eval_zeroshot_aptos_to_odir(D, device)
    fs_any = eval_fixed_split("Any DR (stage >= 1)", 1, D, device)
    fs_ref = eval_fixed_split("Referable DR (stage >= 2)", 2, D, device)
    cv_any = eval_5fold_all_odir("Any DR (stage >= 1)", 1, D, device)
    cv_ref = eval_5fold_all_odir("Referable DR (stage >= 2)", 2, D, device)

    out_path = os.path.join(RESULTS_DIR, "odir5k_optionA_results.pt")
    torch.save({"zeroshot": zs, "fixed_any": fs_any, "fixed_ref": fs_ref, "cv_any": cv_any, "cv_ref": cv_ref}, out_path)
    print(f"\nSaved ODIR-5K results to {out_path}")


if __name__ == "__main__":
    main()
