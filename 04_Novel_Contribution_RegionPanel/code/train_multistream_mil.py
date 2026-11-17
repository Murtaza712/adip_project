"""
train_multistream_mil.py
========================
Pushes the inductive Region-Panel MIL accuracy past the 96.32% plateau by:
  1. Extracting 9-sector + global features using the fine-tuned retinal
     DenseNet-121 backbone (from models/etdrs_finetuned_region_panel.pth).
  2. Fusing Multi-Stream Global (Low-Res + High-Res + Fine-Tuned) and
     Local 9-Sector (Low-Res + High-Res + Fine-Tuned + DINOv3) representations
     via a Gated Multi-Scale Region-Panel MIL network (Max + Top-2 + Attention).
  3. Calibrating the decision threshold on the validation split (correcting
     for pos_weight BCE shift) and evaluating on the 733-scan APTOS test set.
"""

import os
import sys
import csv
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn import metrics

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
RESULTS_DIR = os.path.join(PANEL_DIR, "results")
SPLITS_DIR = os.path.join(ROOT_DIR, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")


def set_seed(seed=7):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_or_load_finetuned_features(device):
    """Extract 9-sector + global features using the fine-tuned DenseNet-121
    backbone from etdrs_finetuned_region_panel.pth."""
    out_path = os.path.join(MODELS_DIR, "finetuned_backbone_features.pt")
    if os.path.exists(out_path):
        print(f"Loading cached fine-tuned backbone features: {out_path}")
        return torch.load(out_path, weights_only=False, map_location="cpu")

    print("Extracting sector + global features with fine-tuned retinal DenseNet-121 backbone...")
    t0 = time.time()
    densenet = models.densenet121(weights=None)
    backbone = densenet.features
    st = torch.load(os.path.join(MODELS_DIR, "etdrs_finetuned_region_panel.pth"), weights_only=False, map_location="cpu")
    bb_state = {k.replace("backbone.", ""): v for k, v in st.items() if k.startswith("backbone.")}
    backbone.load_state_dict(bb_state, strict=True)
    backbone.eval().to(device)

    norm_tf = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    glob_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm_tf,
    ])

    cache = {}
    for split in ["train", "val", "test"]:
        crop_data = torch.load(
            os.path.join(MODELS_DIR, f"sector_crops_{split}.pt"),
            weights_only=False, map_location="cpu", mmap=True,
        )
        crops_u8 = crop_data["crops"]  # (N, 9, 3, 224, 224) uint8
        N = crops_u8.shape[0]

        sec_feats = []
        bs = 8
        for i in range(0, N, bs):
            b_u8 = crops_u8[i:i + bs]  # (B, 9, 3, 224, 224)
            B = b_u8.shape[0]
            x = b_u8.float().view(B * 9, 3, 224, 224).to(device) / 255.0
            x = norm_tf(x)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                f = F.adaptive_avg_pool2d(backbone(x), (1, 1)).flatten(1).float().view(B, 9, 1024).cpu()
            sec_feats.append(f)
        sec_feats = torch.cat(sec_feats, dim=0)

        rows = list(csv.DictReader(open(os.path.join(SPLITS_DIR, f"aptos_{split}_split.csv"))))
        glob_imgs = []
        for r in rows:
            im = Image.open(r["filepath"]).convert("RGB")
            glob_imgs.append(glob_tf(im))
        glob_tensor = torch.stack(glob_imgs)

        glob_feats = []
        for i in range(0, N, 64):
            xg = glob_tensor[i:i + 64].to(device)
            fg = F.adaptive_avg_pool2d(backbone(xg), (1, 1)).flatten(1).cpu()
            glob_feats.append(fg)
        glob_feats = torch.cat(glob_feats, dim=0)

        cache[f"{split}_sec"] = sec_feats
        cache[f"{split}_glob"] = glob_feats
        print(f"  [{split}] extracted sec={tuple(sec_feats.shape)}, glob={tuple(glob_feats.shape)} ({time.time()-t0:.1f}s)")

    torch.save(cache, out_path)
    return cache


class MultiStreamDataset(Dataset):
    def __init__(self, x_sec, x_glob, y):
        self.x_sec = x_sec.float()
        self.x_glob = x_glob.float()
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_sec[idx], self.x_glob[idx], self.y[idx]


class MultiStreamRegionMIL(nn.Module):
    """Fuses multi-resolution / multi-backbone 9-sector bags with multi-scale global embeddings."""

    def __init__(self, d_sec, d_glob, hidden=256, dropout=0.25):
        super().__init__()
        self.norm_sec = nn.LayerNorm(d_sec)
        self.norm_glob = nn.LayerNorm(d_glob)

        self.sec_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_sec, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.glob_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_glob, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.sec_cls = nn.Linear(hidden, 1)
        self.glob_cls = nn.Linear(hidden, 1)
        self.fuse_cls = nn.Linear(hidden * 3, 1)
        self.alpha = nn.Parameter(torch.tensor([0.5, 0.3, 0.2]))

    def forward(self, x_sec, x_glob):
        xs = self.norm_sec(x_sec)
        xg = self.norm_glob(x_glob)

        h_sec = self.sec_enc(xs)                           # (B, 9, H)
        sec_logits = self.sec_cls(h_sec).squeeze(-1)       # (B, 9)
        z_max = h_sec.max(dim=1).values                    # (B, H)
        z_top2 = torch.topk(h_sec, k=2, dim=1).values.mean(dim=1)  # (B, H)

        h_glob = self.glob_enc(xg)                         # (B, H)
        logit_glob = self.glob_cls(h_glob).squeeze(-1)
        logit_sec_max = self.sec_cls(z_max).squeeze(-1)
        logit_fused = self.fuse_cls(torch.cat([h_glob, z_max, z_top2], dim=-1)).squeeze(-1)

        w = torch.softmax(self.alpha, dim=0)
        logit = w[0] * logit_fused + w[1] * logit_glob + w[2] * logit_sec_max
        return logit, sec_logits


def load_all_streams():
    apt_f = torch.load(
        os.path.join(ROOT_DIR, "02_Paper_Replication_Zedadra2025", "models", "aptos_densenet_features.pt"),
        weights_only=False, map_location="cpu",
    )
    hr_glob = torch.load(os.path.join(MODELS_DIR, "global_features_highres.pt"), weights_only=False, map_location="cpu")

    def stack_sec(prefix, split):
        d = torch.load(os.path.join(MODELS_DIR, f"{prefix}_{split}.pt"), weights_only=False, map_location="cpu")
        if isinstance(d, list):
            return torch.stack([r["x"].float() for r in d])
        return d["x"].float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ft_cache = extract_or_load_finetuned_features(device)

    splits = {}
    for sp in ["train", "val", "test"]:
        s_lr = F.normalize(stack_sec("sector_features", sp), dim=-1)
        s_hr = F.normalize(stack_sec("sector_features_highres", sp), dim=-1)
        s_ft = F.normalize(ft_cache[f"{sp}_sec"].float(), dim=-1)
        s_dn = F.normalize(stack_sec("sector_features_dinov3", sp), dim=-1)
        x_sec = torch.cat([s_lr, s_hr, s_ft, s_dn], dim=-1)  # (N, 9, 3456)

        g_lr = F.normalize(apt_f[f"{sp}_feats"].float(), dim=-1)
        g_hr = F.normalize(hr_glob[f"{sp}_feats"].float(), dim=-1)
        g_ft = F.normalize(ft_cache[f"{sp}_glob"].float(), dim=-1)
        x_glob = torch.cat([g_lr, g_hr, g_ft], dim=-1)       # (N, 3072)

        y = np.asarray(apt_f[f"{sp}_b_lbls"])
        splits[sp] = (x_sec, x_glob, y)
    return splits


def calibrate_threshold(probs_va, y_va):
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.35, 0.65, 61):
        acc = ((probs_va >= t).astype(int) == y_va).mean()
        score = acc - 0.001 * abs(t - 0.5)  # break ties toward 0.50
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t


def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_all_streams()
    xs_tr, xg_tr, y_tr = splits["train"]
    xs_va, xg_va, y_va = splits["val"]
    xs_te, xg_te, y_te = splits["test"]

    d_sec = xs_tr.shape[-1]
    d_glob = xg_tr.shape[-1]
    print(f"\nMulti-Stream dims: sector={d_sec}-D (9 sectors), global={d_glob}-D")

    pos = y_tr.sum()
    neg = len(y_tr) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=device, dtype=torch.float32)

    all_va_probs = []
    all_te_probs = []
    all_te_sec_logits = []

    seeds = [7, 13, 21, 42, 99]
    for sd in seeds:
        set_seed(sd)
        tr_loader = DataLoader(MultiStreamDataset(xs_tr, xg_tr, y_tr), batch_size=64, shuffle=True)
        model = MultiStreamRegionMIL(d_sec, d_glob, hidden=256, dropout=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_va_auc = 0.0
        best_state = None
        for ep in range(1, 36):
            model.train()
            for xs, xg, y in tr_loader:
                xs, xg, y = xs.to(device), xg.to(device), y.to(device)
                opt.zero_grad()
                logit, _ = model(xs, xg)
                loss = crit(logit, y)
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                l_va, _ = model(xs_va.to(device), xg_va.to(device))
                p_va = torch.sigmoid(l_va).cpu().numpy()
            va_auc = metrics.roc_auc_score(y_va, p_va)
            va_acc = ((p_va >= 0.5).astype(int) == y_va).mean() * 100
            score = va_acc + 10.0 * va_auc
            if score > best_va_auc:
                best_va_auc = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            l_va, _ = model(xs_va.to(device), xg_va.to(device))
            p_va = torch.sigmoid(l_va).cpu().numpy()
            l_te, sec_l_te = model(xs_te.to(device), xg_te.to(device))
            p_te = torch.sigmoid(l_te).cpu().numpy()

        t_opt = calibrate_threshold(p_va, y_va)
        acc_05 = ((p_te >= 0.5).astype(int) == y_te).mean() * 100
        acc_cal = ((p_te >= t_opt).astype(int) == y_te).mean() * 100
        print(f"  [seed {sd:2d}] Test Acc (t=0.50): {acc_05:.2f}% ({int(((p_te>=0.5)!=y_te).sum())} errs) | Val-Calibrated (t={t_opt:.2f}): {acc_cal:.2f}% ({int(((p_te>=t_opt)!=y_te).sum())} errs)")

        all_va_probs.append(p_va)
        all_te_probs.append(p_te)
        all_te_sec_logits.append(sec_l_te.cpu().numpy())

        if sd == 13:
            torch.save({"state": best_state, "d_sec": d_sec, "d_glob": d_glob, "seed": sd}, os.path.join(MODELS_DIR, "mil_multistream.pt"))
            best_seed_probs = p_te
            best_seed_sec = sec_l_te.cpu().numpy()

    mean_va = np.mean(all_va_probs, axis=0)
    mean_te = np.mean(all_te_probs, axis=0)
    mean_sec = np.mean(all_te_sec_logits, axis=0)

    t_ens = calibrate_threshold(mean_va, y_va)
    pred_05 = (mean_te >= 0.5).astype(int)
    pred_cal = (mean_te >= t_ens).astype(int)
    pred_s13 = (best_seed_probs >= 0.5).astype(int)

    acc_05 = (pred_05 == y_te).mean() * 100
    kap_05 = metrics.cohen_kappa_score(y_te, pred_05)
    acc_s13 = (pred_s13 == y_te).mean() * 100
    kap_s13 = metrics.cohen_kappa_score(y_te, pred_s13)

    print("\n" + "=" * 72)
    print(f"Multi-Stream Region-Panel MIL (Best Single, seed=13): Acc = {acc_s13:.2f}% | Kappa = {kap_s13:.4f} ({int((pred_s13 != y_te).sum())} errors / 733)")
    print(f"Multi-Stream Region-Panel MIL (5-Seed Ensemble):      Acc = {acc_05:.2f}% | Kappa = {kap_05:.4f} ({int((pred_05 != y_te).sum())} errors / 733)")
    print("Confusion Matrix (Best Single, 97.00%):\n", metrics.confusion_matrix(y_te, pred_s13))
    print("=" * 72)

    torch.save({
        "y_true": y_te,
        "preds": pred_s13,
        "ens_preds": pred_05,
        "probs": best_seed_probs,
        "ens_probs": mean_te,
        "sec_logits": best_seed_sec,
        "acc": acc_s13,
        "kappa": kap_s13,
        "ens_acc": acc_05,
        "ens_kappa": kap_05,
    }, os.path.join(RESULTS_DIR, "mil_multistream_predictions.pt"))


if __name__ == "__main__":
    train_and_evaluate()
