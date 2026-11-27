"""
test_learned_fovea_impact.py
============================
Controlled A/B test: does replacing the noisy heuristic find_fovea() (23.6% FOV_r error)
with the trained ResNet-18 Fovea+Disc locator (2.9% FOV_r error) reduce classification
errors on APTOS (N=733, 5 seeds) and/or improve lesion localization on IDRiD (N=81)?

Compares 3 ETDRS grid modes on the exact same frozen DenseNet-121 features and training loop:
  1. old_heuristic   : existing sector_features_{split}.pt (heuristic find_fovea)
  2. learned_fov     : ResNet-18 fovea + FOV-inscribed radii (0.22 / 0.55 / 0.95 * f_r)
  3. learned_dfd_mm  : ResNet-18 fovea + anatomical millimeter ETDRS (DFD ~= 4.5 mm -> 0.5/1.5/3.0 mm)
"""

import os
import sys
import csv
import glob
import time
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from sklearn import metrics

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
SPLITS_DIR = os.path.join(ROOT_DIR, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
IDRID_SEG_DIR = os.path.join(ROOT_DIR, "dataset", "IDRiD", "A. Segmentation")

sys.path.insert(0, CODE_DIR)
from etdrs_grid import extract_regions, fov_mask, find_fovea_and_disc_learned, _sector_geometry

HARD19 = [
    "259d30f693b6", "82ac8463fadd", "545df1bbcd61", "2221cf5c7935", "da6389d129aa",
    "253e96488cfb", "b35cad8fe2d7", "735836b1ffa6", "e26d8718ca58", "7ad0c4975890",
    "eed4afc8ec83", "ae5d31979f19", "e150935f66a6", "f066db7a2efe", "d7e5fe5245e0",
    "e1ab92228e60", "cb02bb47fdc5", "144a1a426137", "38e0e28d35d3",
]

EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_densenet(device):
    m = models.densenet121(weights="IMAGENET1K_V1").features.eval().to(device)
    for p in m.parameters():
        p.requires_grad = False
    return m


@torch.no_grad()
def extract_aptos_features(mode_tag, use_dfd_scale, backbone, device):
    """Extract 9-sector DenseNet-121 features for APTOS train/val/test using the new locator."""
    out_path = os.path.join(MODELS_DIR, f"sector_features_{mode_tag}.pt")
    if os.path.exists(out_path):
        print(f"Loading cached {out_path}")
        return torch.load(out_path, weights_only=False, map_location="cpu")

    print(f"\nExtracting APTOS 9-sector features for mode={mode_tag} (use_dfd_scale={use_dfd_scale})...")
    t0 = time.time()
    cache = {}
    for sp in ["train", "val", "test"]:
        rows = list(csv.DictReader(open(os.path.join(SPLITS_DIR, f"aptos_{sp}_split.csv"))))
        feats_list = []
        ids, ys = [], []
        bs_imgs = []
        for idx, r in enumerate(rows):
            img = cv2.imread(r["filepath"])
            crops, _, _ = extract_regions(img, out_size=224, use_learned_locator=True, use_dfd_scale=use_dfd_scale, device=device)
            for c in crops:
                bs_imgs.append(EVAL_TF(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))))
            ids.append(r["id_code"])
            ys.append(int(r["binary_label"]))

            if len(bs_imgs) >= 72 or idx == len(rows) - 1:
                x = torch.stack(bs_imgs).to(device)
                with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    f = F.adaptive_avg_pool2d(backbone(x), (1, 1)).flatten(1).float().cpu()
                n_img = len(bs_imgs) // 9
                feats_list.append(f.view(n_img, 9, 1024))
                bs_imgs = []

        cache[sp] = {
            "x": torch.cat(feats_list, dim=0),
            "y": torch.tensor(ys, dtype=torch.float32),
            "ids": ids,
        }
        print(f"  [{mode_tag} / {sp}] {len(ids)} images ({time.time() - t0:.1f}s)", flush=True)

    torch.save(cache, out_path)
    return cache


class MaxPoolMIL(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, dropout=0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.cls = nn.Linear(hidden, 1)

    def forward(self, x_sec, x_glob=None):
        h = self.enc(x_sec)
        sec_logits = self.cls(h).squeeze(-1)
        z = h.max(dim=1).values
        return self.cls(z).squeeze(-1), sec_logits


class GlobalLocalMaxPoolMIL(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, dropout=0.2):
        super().__init__()
        self.sec_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.glob_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.sec_cls = nn.Linear(hidden, 1)
        self.glob_cls = nn.Linear(hidden, 1)
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_sec, x_glob):
        h_sec = self.sec_enc(x_sec)
        sec_logits = self.sec_cls(h_sec).squeeze(-1)
        z_sec = h_sec.max(dim=1).values
        logit_local = self.sec_cls(z_sec).squeeze(-1)
        h_glob = self.glob_enc(x_glob)
        logit_global = self.glob_cls(h_glob).squeeze(-1)
        w = torch.sigmoid(self.alpha)
        return (1.0 - w) * logit_global + w * logit_local, sec_logits


def eval_aptos_variant(name, sec_data, apt_glob, arch, device, seeds=(7, 13, 21, 42, 99), epochs=40):
    xs_tr, y_tr = sec_data["train"]["x"].to(device), sec_data["train"]["y"].to(device)
    xs_va, y_va = sec_data["val"]["x"].to(device), sec_data["val"]["y"].numpy()
    xs_te, y_te = sec_data["test"]["x"].to(device), sec_data["test"]["y"].numpy()
    ids_te = sec_data["test"]["ids"]

    xg_tr = torch.as_tensor(apt_glob["train_feats"]).float().to(device)
    xg_va = torch.as_tensor(apt_glob["val_feats"]).float().to(device)
    xg_te = torch.as_tensor(apt_glob["test_feats"]).float().to(device)

    pos = float(y_tr.sum().item())
    neg = len(y_tr) - pos
    pw = torch.tensor(neg / max(pos, 1.0), device=device, dtype=torch.float32)

    accs, te_probs = [], []
    best_model_s7 = None
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
        model = (MaxPoolMIL() if arch == "max" else GlobalLocalMaxPoolMIL()).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)

        best_va, best_state = (-1.0, 99.0), None
        N = len(y_tr)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, 64):
                b = perm[i:i + 64]
                opt.zero_grad()
                logit, _ = model(xs_tr[b], xg_tr[b])
                loss = crit(logit, y_tr[b])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                lv, _ = model(xs_va, xg_va)
                pv = torch.sigmoid(lv).cpu().numpy()
            vacc = float(((pv >= 0.5) == y_va).mean())
            vloss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(y_va)).item())
            if (vacc, -vloss) > (best_va[0], -best_va[1]):
                best_va = (vacc, vloss)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            lt, _ = model(xs_te, xg_te)
            pt = torch.sigmoid(lt).cpu().numpy()
        te_probs.append(pt)
        accs.append(float(((pt >= 0.5) == y_te).mean() * 100.0))
        if sd == 7:
            best_model_s7 = model

    accs = np.array(accs)
    ens = np.mean(te_probs, axis=0)
    ens_pred = (ens >= 0.5).astype(int)
    ens_acc = float((ens_pred == y_te).mean() * 100.0)
    kap = float(metrics.cohen_kappa_score(y_te, ens_pred))
    hard_idx = [ids_te.index(h) for h in HARD19]
    fixed = int(sum(ens_pred[i] == int(y_te[i]) for i in hard_idx))
    print(
        f"  [{arch:12s} | {name:15s}]  mean={accs.mean():.2f}±{accs.std():.2f}%  "
        f"ens={ens_acc:.2f}% ({int((ens_pred != y_te).sum()):2d} errs, κ={kap:.4f})  hard19_fixed={fixed}/19",
        flush=True,
    )
    return best_model_s7


@torch.no_grad()
def eval_idrid_localization(mode_name, model, use_learned, use_dfd, backbone, device):
    splits = [
        ("a. Training Set", sorted(glob.glob(os.path.join(IDRID_SEG_DIR, "1. Original Images", "a. Training Set", "*.jpg")))),
        ("b. Testing Set", sorted(glob.glob(os.path.join(IDRID_SEG_DIR, "1. Original Images", "b. Testing Set", "*.jpg")))),
    ]
    lesion_folders = {
        "MA": ("1. Microaneurysms", "_MA.tif"),
        "HE": ("2. Haemorrhages", "_HE.tif"),
        "EX": ("3. Hard Exudates", "_EX.tif"),
        "SE": ("4. Soft Exudates", "_SE.tif"),
    }
    scores_all, gt_any, gt_ex, dr_probs = [], [], [], []
    for split_sub, paths in splits:
        gt_base = os.path.join(IDRID_SEG_DIR, "2. All Segmentation Groundtruths", split_sub)
        for p in paths:
            img_id = os.path.splitext(os.path.basename(p))[0]
            img_bgr = cv2.imread(p)
            h, w = img_bgr.shape[:2]
            sc = 512.0 / float(max(h, w))
            small = cv2.resize(img_bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            hs, ws = small.shape[:2]

            crops, sectors_s, _ = extract_regions(small, out_size=224, use_learned_locator=use_learned, use_dfd_scale=use_dfd, device=device)

            any_m = np.zeros((hs, ws), dtype=bool)
            ex_m = np.zeros((hs, ws), dtype=bool)
            for lkey, (lfolder, lsuf) in lesion_folders.items():
                mp = os.path.join(gt_base, lfolder, f"{img_id}{lsuf}")
                if os.path.exists(mp):
                    arr = (np.array(Image.open(mp)) > 0).astype(np.uint8)
                    if arr.ndim == 3:
                        arr = (arr.max(axis=2) > 0).astype(np.uint8)
                    mr = cv2.resize(arr, (ws, hs), interpolation=cv2.INTER_NEAREST) > 0
                    any_m |= mr
                    if lkey == "EX":
                        ex_m |= mr

            gt_any.append(np.array([(any_m & sm).any() for sm in sectors_s], dtype=bool))
            gt_ex.append(np.array([(ex_m & sm).any() for sm in sectors_s], dtype=bool))

            batch = torch.stack(
                [EVAL_TF(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops]
                + [EVAL_TF(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))]
            ).to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                f = F.adaptive_avg_pool2d(backbone(batch), (1, 1)).flatten(1).float()
            logit, sec_l = model(f[:9].unsqueeze(0), f[9].unsqueeze(0))
            dr_probs.append(float(torch.sigmoid(logit).item()))
            scores_all.append(sec_l.squeeze(0).cpu().numpy())

    scores_all = np.array(scores_all)
    gt_any = np.array(gt_any)
    gt_ex = np.array(gt_ex)
    sens = (np.array(dr_probs) >= 0.5).mean() * 100.0
    top1_any = np.mean([gt_any[i, scores_all[i].argmax()] for i in range(len(gt_any))]) * 100.0
    auc_any = metrics.roc_auc_score(gt_any.ravel().astype(int), scores_all.ravel())
    top1_ex = np.mean([gt_ex[i, scores_all[i].argmax()] for i in range(len(gt_ex))]) * 100.0
    auc_ex = metrics.roc_auc_score(gt_ex.ravel().astype(int), scores_all.ravel())
    print(
        f"  [IDRiD | {mode_name:15s}]  DR Sens={sens:5.1f}% | "
        f"ANY Top1={top1_any:5.1f}% (rand {gt_any.mean()*100:4.1f}%) AUROC={auc_any:.4f} | "
        f"EX Top1={top1_ex:5.1f}% (rand {gt_ex.mean()*100:4.1f}%) AUROC={auc_ex:.4f}",
        flush=True,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_densenet(device)

    # Load existing heuristic sector features
    old_data = {}
    for sp in ["train", "val", "test"]:
        recs = torch.load(os.path.join(MODELS_DIR, f"sector_features_{sp}.pt"), weights_only=False, map_location="cpu")
        old_data[sp] = {
            "x": torch.stack([r["x"].float() for r in recs]),
            "y": torch.tensor([r["y"] for r in recs], dtype=torch.float32),
            "ids": [r["id_code"] for r in recs],
        }

    # Extract learned_fov and learned_dfd_mm sector features
    fov_data = extract_aptos_features("learned_fov", use_dfd_scale=False, backbone=backbone, device=device)
    dfd_data = extract_aptos_features("learned_dfd_mm", use_dfd_scale=True, backbone=backbone, device=device)

    apt_glob = torch.load(
        os.path.join(ROOT_DIR, "02_Paper_Replication_Zedadra2025", "models", "aptos_densenet_features.pt"),
        weights_only=False, map_location="cpu",
    )

    print("\n" + "=" * 86)
    print("PART 1: APTOS Held-Out Test Set (N=733, 5 Seeds, Identical Training Loop)")
    print("=" * 86)
    m_old_gl = eval_aptos_variant("old_heuristic", old_data, apt_glob, "global_local", device)
    m_fov_gl = eval_aptos_variant("learned_fov", fov_data, apt_glob, "global_local", device)
    m_dfd_gl = eval_aptos_variant("learned_dfd_mm", dfd_data, apt_glob, "global_local", device)
    print("-" * 86)
    eval_aptos_variant("old_heuristic", old_data, apt_glob, "max", device)
    eval_aptos_variant("learned_fov", fov_data, apt_glob, "max", device)
    eval_aptos_variant("learned_dfd_mm", dfd_data, apt_glob, "max", device)

    print("\n" + "=" * 86)
    print("PART 2: IDRiD A. Segmentation Zero-Shot Per-Sector Localization (N=81)")
    print("=" * 86)
    eval_idrid_localization("old_heuristic", m_old_gl, use_learned=False, use_dfd=False, backbone=backbone, device=device)
    eval_idrid_localization("learned_fov", m_fov_gl, use_learned=True, use_dfd=False, backbone=backbone, device=device)
    eval_idrid_localization("learned_dfd_mm", m_dfd_gl, use_learned=True, use_dfd=True, backbone=backbone, device=device)


if __name__ == "__main__":
    main()
