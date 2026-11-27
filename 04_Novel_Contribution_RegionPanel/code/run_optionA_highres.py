"""
run_optionA_highres.py
======================
Option A (ETDRS 9-Sector Region-Panel + ResNet-18 Fovea Locator) upgraded to
NATIVE HIGH-RESOLUTION APTOS scans (streamed from ~/Downloads/archive.zip).

In a single pass over the 3,662 native-res scans:
  1. Detects FOV circle & predicts exact Fovea (fx, fy) via models/fovea_disc_locator.pt.
  2. Builds both:
       - Raw RGB native high-res masked 9-sector ETDRS crops + tight FOV global crop
       - Ben Graham illumination-normalized (local Gaussian subtraction + eroded rim)
         native high-res masked 9-sector ETDRS crops + tight FOV global crop
  3. Extracts frozen ImageNet DenseNet-121 features (1024-D) for all crops.
  4. Runs a controlled 5-seed GlobalLocalMaxPoolMIL evaluation (val-only selection)
     comparing Low-Res vs High-Res RGB vs High-Res Ben Graham vs Dual-View (RGB+BG).
"""

import os
import sys
import csv
import math
import time
import random
import zipfile
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn import metrics

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PANEL_DIR)
MODELS_DIR = os.path.join(PANEL_DIR, "models")
RESULTS_DIR = os.path.join(PANEL_DIR, "results")
SPLITS_DIR = os.path.join(ROOT_DIR, "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")
ZIP_PATH = os.path.expanduser("~/Downloads/archive.zip")
ZIP_PREFIX = "aptos2019-blindness-detection/train_images"

sys.path.insert(0, CODE_DIR)
from etdrs_grid import _get_learned_locator, _sector_geometry

HARD19 = [
    "259d30f693b6", "82ac8463fadd", "545df1bbcd61", "2221cf5c7935", "da6389d129aa",
    "253e96488cfb", "b35cad8fe2d7", "735836b1ffa6", "e26d8718ca58", "7ad0c4975890",
    "eed4afc8ec83", "ae5d31979f19", "e150935f66a6", "f066db7a2efe", "d7e5fe5245e0",
    "e1ab92228e60", "cb02bb47fdc5", "144a1a426137", "38e0e28d35d3",
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def img_to_norm_tensor(bgr_224):
    rgb = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(rgb).permute(2, 0, 1)


def ben_graham_normalize(sq_bgr):
    """Apply Ben Graham local-mean illumination subtraction + rim masking on a square FOV image."""
    s = sq_bgr.shape[0]
    sigma = max(3.0, s / 20.0)
    blur = cv2.GaussianBlur(sq_bgr, (0, 0), sigmaX=sigma)
    bg = cv2.addWeighted(sq_bgr, 4.0, blur, -4.0, 128.0)
    # Trim outermost 4% rim to suppress circular edge flare
    yy, xx = np.mgrid[0:s, 0:s]
    c = s / 2.0
    r = c * 0.94
    inner = ((xx - c) ** 2 + (yy - c) ** 2) <= (r * r)
    out = np.zeros_like(bg)
    out[inner] = bg[inner]
    return out


def fov_tight_square(img_bgr, target_side=1024):
    """Crop fundus tightly to its circular FOV square and resize to target_side x target_side."""
    h, w = img_bgr.shape[:2]
    sc = min(1.0, 384.0 / float(max(h, w)))
    small = cv2.resize(img_bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 15)
    if len(xs) < 200:
        cx, cy = w / 2.0, h / 2.0
        half = min(w, h) / 2.0
    else:
        inv = 1.0 / sc
        x0, x1 = xs.min() * inv, (xs.max() + 1) * inv
        y0, y1 = ys.min() * inv, (ys.max() + 1) * inv
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half = max(x1 - x0, y1 - y0) / 2.0

    side = max(2, int(round(2.0 * half)))
    ox0 = int(round(cx - half))
    oy0 = int(round(cy - half))
    canvas = np.zeros((side, side, 3), dtype=img_bgr.dtype)
    sx0, sy0 = max(0, ox0), max(0, oy0)
    sx1, sy1 = min(w, ox0 + side), min(h, oy0 + side)
    canvas[sy0 - oy0:sy0 - oy0 + (sy1 - sy0), sx0 - ox0:sx0 - ox0 + (sx1 - sx0)] = img_bgr[sy0:sy1, sx0:sx1]
    sq = cv2.resize(canvas, (target_side, target_side), interpolation=cv2.INTER_AREA)
    return sq


def extract_masked_crops_from_square(sq_bgr, fovea_xy, out_size=224):
    """Build 9 masked ETDRS sector crops + 1 global crop from a square FOV image."""
    s = sq_bgr.shape[0]
    f_r = s / 2.0
    # Compute sector geometry on a 256x256 mask grid, then apply cleanly to native 1024x1024 square
    m_side = 256
    m_sc = m_side / float(s)
    yy, xx = np.mgrid[0:m_side, 0:m_side]
    c = m_side / 2.0
    fov_m = (((xx - c) ** 2 + (yy - c) ** 2) <= ((c * 0.96) ** 2)).astype(np.uint8)
    r1, r2, r3 = c * 0.22, c * 0.55, c * 0.95
    sectors_m = _sector_geometry((m_side, m_side), (fovea_xy[0] * m_sc, fovea_xy[1] * m_sc), r1, r2, r3, fov_m)

    inv = float(s) / float(m_side)
    crops = []
    for m_s in sectors_m:
        if m_s.sum() < 4:
            crops.append(np.zeros((out_size, out_size, 3), dtype=np.uint8))
            continue
        ys, xs = np.where(m_s)
        r0 = max(0, int(ys.min() * inv))
        r1_i = min(s, int((ys.max() + 1) * inv))
        c0 = max(0, int(xs.min() * inv))
        c1_i = min(s, int((xs.max() + 1) * inv))

        crop_hr = sq_bgr[r0:r1_i, c0:c1_i].copy()
        m_hr = cv2.resize(
            m_s[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8),
            (c1_i - c0, r1_i - r0),
            interpolation=cv2.INTER_NEAREST,
        )
        crop_hr = crop_hr * m_hr[:, :, None]
        ch, cw = crop_hr.shape[:2]
        side = max(ch, cw)
        py = (side - ch) // 2
        px = (side - cw) // 2
        crop_sq = np.pad(crop_hr, ((py, side - ch - py), (px, side - cw - px), (0, 0)), mode="constant", constant_values=0)
        crops.append(cv2.resize(crop_sq, (out_size, out_size), interpolation=cv2.INTER_AREA))

    glob_crop = cv2.resize(sq_bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crops, glob_crop


class ZipSquareDataset(Dataset):
    """Parallel CPU workers decode PNGs from archive.zip -> 1024x1024 tight FOV squares."""

    def __init__(self, rows, archive_path=ZIP_PATH):
        self.rows = rows
        self.archive_path = archive_path
        self.zf = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        if self.zf is None:
            self.zf = zipfile.ZipFile(self.archive_path)
        r = self.rows[idx]
        raw = self.zf.read(f"{ZIP_PREFIX}/{r['id_code']}.png")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        sq = fov_tight_square(img, target_side=1024)
        # 256x256 input for ResNet-18 Fovea locator
        rgb_256 = cv2.cvtColor(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_256 = (rgb_256 - MEAN) / STD
        loc_t = torch.from_numpy(rgb_256).permute(2, 0, 1)
        return sq, loc_t, idx


@torch.no_grad()
def extract_or_load_highres_optionA(device, *, out_path=None, locator_path=None,
                                   archive_path=ZIP_PATH, rebuild=False):
    out_path = out_path or os.path.join(MODELS_DIR, "optionA_highres_features.pt")
    if not rebuild and os.path.exists(out_path):
        print(f"Loading cached {out_path}")
        return torch.load(out_path, weights_only=False, map_location="cpu")

    locator_options = {"ckpt_path": os.fspath(locator_path)} if locator_path is not None else {}
    loc_net, _, _ = _get_learned_locator(device=device, **locator_options)
    assert loc_net is not None, "Missing models/fovea_disc_locator.pt!"
    densenet = models.densenet121(weights="IMAGENET1K_V1").features.eval().to(device)
    for p in densenet.parameters():
        p.requires_grad = False

    data = {}
    for split in ["val", "test", "train"]:
        rows = list(csv.DictReader(open(os.path.join(SPLITS_DIR, f"aptos_{split}_split.csv"))))
        N = len(rows)
        loader = DataLoader(ZipSquareDataset(rows, archive_path), batch_size=8, num_workers=4, shuffle=False)

        rgb_sec = torch.zeros(N, 9, 1024, dtype=torch.float16)
        rgb_glob = torch.zeros(N, 1024, dtype=torch.float16)
        bg_sec = torch.zeros(N, 9, 1024, dtype=torch.float16)
        bg_glob = torch.zeros(N, 1024, dtype=torch.float16)

        t0 = time.time()
        done = 0
        for sq_batch, loc_batch, idxs in loader:
            B = loc_batch.shape[0]
            # 1. Batch ResNet-18 Fovea prediction with H-flip TTA
            loc_in = loc_batch.to(device)
            loc_flip = torch.flip(loc_in, dims=[-1])
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                p1 = loc_net(loc_in).float().cpu().numpy()
                p2 = loc_net(loc_flip).float().cpu().numpy()
            fx_n = 0.5 * (p1[:, 0] + (1.0 - p2[:, 0]))
            fy_n = 0.5 * (p1[:, 1] + p2[:, 1])

            # 2. Extract masked RGB & Ben Graham crops for each image in batch
            rgb_tensors, bg_tensors = [], []
            sq_np = sq_batch.numpy()
            for b in range(B):
                sq_b = sq_np[b]
                fovea_xy = (float(fx_n[b] * 1024.0), float(fy_n[b] * 1024.0))
                r_crops, r_glob = extract_masked_crops_from_square(sq_b, fovea_xy, out_size=224)
                bg_sq = ben_graham_normalize(sq_b)
                b_crops, b_glob = extract_masked_crops_from_square(bg_sq, fovea_xy, out_size=224)

                for c in r_crops + [r_glob]:
                    rgb_tensors.append(img_to_norm_tensor(c))
                for c in b_crops + [b_glob]:
                    bg_tensors.append(img_to_norm_tensor(c))

            # 3. Embed through frozen DenseNet-121
            x_rgb = torch.stack(rgb_tensors).to(device)  # (B*10, 3, 224, 224)
            x_bg = torch.stack(bg_tensors).to(device)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                f_rgb = F.adaptive_avg_pool2d(densenet(x_rgb), (1, 1)).flatten(1).view(B, 10, 1024).half().cpu()
                f_bg = F.adaptive_avg_pool2d(densenet(x_bg), (1, 1)).flatten(1).view(B, 10, 1024).half().cpu()

            rgb_sec[idxs] = f_rgb[:, :9, :]
            rgb_glob[idxs] = f_rgb[:, 9, :]
            bg_sec[idxs] = f_bg[:, :9, :]
            bg_glob[idxs] = f_bg[:, 9, :]

            done += B
            if done % 200 < 8 or done == N:
                print(f"  [{split}] {done}/{N} ({done / max(time.time() - t0, 1e-6):.1f} img/s)", flush=True)

        data[split] = {
            "rgb_sec": rgb_sec,
            "rgb_glob": rgb_glob,
            "bg_sec": bg_sec,
            "bg_glob": bg_glob,
            "ids": [r["id_code"] for r in rows],
            "y": torch.tensor([int(r["binary_label"]) for r in rows], dtype=torch.float32),
            "stage": torch.tensor([int(r["diagnosis"]) for r in rows], dtype=torch.long),
        }
        print(f"[{split}] cached in {time.time() - t0:.1f}s", flush=True)

    torch.save(data, out_path)
    print(f"Saved {out_path}")
    return data


class GlobalLocalMaxPoolMIL(nn.Module):
    def __init__(self, d_sec=1024, d_glob=1024, hidden=256, dropout=0.25):
        super().__init__()
        self.sec_norm = nn.LayerNorm(d_sec)
        self.glob_norm = nn.LayerNorm(d_glob)
        self.sec_enc = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_sec, hidden), nn.GELU(), nn.Dropout(dropout * 0.5))
        self.glob_enc = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_glob, hidden), nn.GELU(), nn.Dropout(dropout * 0.5))
        self.sec_cls = nn.Linear(hidden, 1)
        self.glob_cls = nn.Linear(hidden, 1)
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_sec, x_glob):
        h_sec = self.sec_enc(self.sec_norm(x_sec))
        sec_logits = self.sec_cls(h_sec).squeeze(-1)
        z_sec = h_sec.max(dim=1).values
        logit_local = self.sec_cls(z_sec).squeeze(-1)
        h_glob = self.glob_enc(self.glob_norm(x_glob))
        logit_global = self.glob_cls(h_glob).squeeze(-1)
        w = torch.sigmoid(self.alpha)
        return (1.0 - w) * logit_global + w * logit_local, sec_logits


def train_5seeds(name, xs_tr, xg_tr, y_tr, xs_va, xg_va, y_va, xs_te, xg_te, y_te, ids_te, device, seeds=(7, 13, 21, 42, 99), epochs=40, *, states=None):
    xs_tr, xg_tr, y_tr = xs_tr.to(device), xg_tr.to(device), y_tr.to(device)
    xs_va, xg_va = xs_va.to(device), xg_va.to(device)
    xs_te, xg_te = xs_te.to(device), xg_te.to(device)
    y_va_np, y_te_np = y_va.numpy(), y_te.numpy()

    pos = float(y_tr.sum().item())
    neg = len(y_tr) - pos
    pw = torch.tensor(neg / max(pos, 1.0), device=device, dtype=torch.float32)

    accs, te_probs = [], []
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
        model = GlobalLocalMaxPoolMIL(xs_tr.shape[-1], xg_tr.shape[-1]).to(device)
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
            vacc = float(((pv >= 0.5) == y_va_np).mean())
            vloss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(y_va_np)).item())
            if (vacc, -vloss) > (best_va[0], -best_va[1]):
                best_va = (vacc, vloss)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        if states is not None:
            states.append(best_state)
        model.eval()
        with torch.no_grad():
            lt, _ = model(xs_te, xg_te)
            pt = torch.sigmoid(lt).cpu().numpy()
        te_probs.append(pt)
        accs.append(float(((pt >= 0.5) == y_te_np).mean() * 100.0))

    accs = np.array(accs)
    ens = np.mean(te_probs, axis=0)
    ens_pred = (ens >= 0.5).astype(int)
    ens_acc = float((ens_pred == y_te_np).mean() * 100.0)
    kap = float(metrics.cohen_kappa_score(y_te_np, ens_pred))
    hard_idx = [ids_te.index(h) for h in HARD19]
    fixed = int(sum(ens_pred[i] == int(y_te_np[i]) for i in hard_idx))
    fixed_ids = [HARD19[k][:8] for k, i in enumerate(hard_idx) if ens_pred[i] == int(y_te_np[i])]
    print(
        f"  {name:34s}  per-seed={np.round(accs, 2)}  mean={accs.mean():.2f}±{accs.std():.2f}%  "
        f"ens={ens_acc:.2f}% ({int((ens_pred != y_te_np).sum()):2d} errs, κ={kap:.4f})  hard19={fixed}/19 {fixed_ids}",
        flush=True,
    )
    return ens, accs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    D = extract_or_load_highres_optionA(device)

    tr, va, te = D["train"], D["val"], D["test"]
    print("\n" + "=" * 100)
    print("OPTION A (ETDRS 9-Sector GlobalLocalMaxPoolMIL + ResNet-18 Fovea) — NATIVE HIGH-RES EVALUATION (N=733)")
    print("=" * 100)

    r_rgb = train_5seeds(
        "OptionA High-Res RGB",
        tr["rgb_sec"].float(), tr["rgb_glob"].float(), tr["y"],
        va["rgb_sec"].float(), va["rgb_glob"].float(), va["y"],
        te["rgb_sec"].float(), te["rgb_glob"].float(), te["y"], te["ids"], device,
    )
    r_bg = train_5seeds(
        "OptionA High-Res BenGraham",
        tr["bg_sec"].float(), tr["bg_glob"].float(), tr["y"],
        va["bg_sec"].float(), va["bg_glob"].float(), va["y"],
        te["bg_sec"].float(), te["bg_glob"].float(), te["y"], te["ids"], device,
    )
    r_dual = train_5seeds(
        "OptionA High-Res Dual (RGB+BG)",
        torch.cat([tr["rgb_sec"].float(), tr["bg_sec"].float()], dim=-1),
        torch.cat([tr["rgb_glob"].float(), tr["bg_glob"].float()], dim=-1),
        tr["y"],
        torch.cat([va["rgb_sec"].float(), va["bg_sec"].float()], dim=-1),
        torch.cat([va["rgb_glob"].float(), va["bg_glob"].float()], dim=-1),
        va["y"],
        torch.cat([te["rgb_sec"].float(), te["bg_sec"].float()], dim=-1),
        torch.cat([te["rgb_glob"].float(), te["bg_glob"].float()], dim=-1),
        te["y"], te["ids"], device,
    )

    torch.save({
        "rgb": {"ens_probs": r_rgb[0], "accs": r_rgb[1]},
        "bg": {"ens_probs": r_bg[0], "accs": r_bg[1]},
        "dual": {"ens_probs": r_dual[0], "accs": r_dual[1]},
        "y_true": te["y"].numpy(),
        "ids": te["ids"],
    }, os.path.join(RESULTS_DIR, "optionA_highres_results.pt"))


if __name__ == "__main__":
    main()
