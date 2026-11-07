"""
train_finetune.py
=================
End-to-end fine-tuning of DenseNet121 on ETDRS 9-sector crops.

Architecture:
    9 sector crops (224x224) per image
        -> shared trainable DenseNet121 (ImageNet init)
        -> GAP -> 9 x 1024 features
        -> 9 lightweight sector heads (1024 -> 256 -> 128 -> 1)
        -> max-pool fusion (any sector fires -> DR)
        -> binary DR logit

Training:
    - BCEWithLogitsLoss with class weighting
    - Differential LR: backbone 1e-4, heads 1e-3
    - Cosine annealing, val-accuracy early stopping
    - Augmentation: h-flip, rotation, color jitter
    - TTA at eval: 5 transforms

Usage:
    python train_finetune.py --epochs 30 --batch 8 --lr 1e-4 --head-lr 1e-3
    # GPU: add --device cuda
"""

import os, sys, time, argparse, random
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2, numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn import metrics

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from etdrs_grid import extract_regions

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                          "02_Paper_Replication_Zedadra2025", "dataset", "aptos2019")


def load_split(name):
    import csv
    path = os.path.join(SPLITS_DIR, f"aptos_{name}_split.csv")
    return list(csv.DictReader(open(path)))


# --- Augmentation (fundus-safe: no elastic deformations) ---
# NOTE: transforms applied directly on (9, 3, 224, 224) tensors — no PIL, ~10x faster
train_aug = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
eval_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class SectorImageDataset(Dataset):
    """Each sample: 9 sector crops (224x224) + binary label.

    If crop_cache is provided (dict with 'crops' (N,9,3,224,224) uint8 and
    'labels' (N,)), loads from cache (fast). Otherwise extracts on-the-fly.
    """
    def __init__(self, rows, augment=False, crop_cache=None):
        self.rows = rows
        self.augment = augment
        self.crop_cache = crop_cache
        if crop_cache is not None:
            self.crops = crop_cache["crops"]          # (N, 9, 3, 224, 224) uint8
            self.labels = crop_cache["labels"]        # (N,)
        else:
            self.crops = None
            self.labels = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        if self.crop_cache is not None:
            crops_uint8 = self.crops[idx]              # (9, 3, 224, 224) uint8
            label = int(self.labels[idx].item())
        else:
            row = self.rows[idx]
            img = cv2.imread(row["filepath"])
            crops, sectors, meta = extract_regions(img, out_size=224)
            crops_uint8 = torch.stack([
                torch.from_numpy(cv2.cvtColor(c, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
                for c in crops
            ])  # (9, 3, 224, 224) uint8
            label = int(self.rows[idx]["binary_label"])

        # Convert to float and apply augmentation/normalization (pure torch, no PIL)
        x = crops_uint8.float() / 255.0  # (9, 3, 224, 224)
        if self.augment:
            x = train_aug(x)
        else:
            x = eval_transform(x)
        y = torch.tensor(label, dtype=torch.float32)
        return x, y


class FineTuneMIL(nn.Module):
    def __init__(self, hidden=256, dropout=0.3, freeze_early=True):
        super().__init__()
        densenet = models.densenet121(weights="IMAGENET1K_V1")
        self.backbone = densenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze early blocks: only train denseblock4 + norm5.
        # DenseNet stores all previous feature maps (concatenation) which
        # causes huge activation memory. Freezing early blocks cuts it ~60%.
        if freeze_early:
            for name, param in self.backbone.named_parameters():
                if "denseblock4" not in name and "norm5" not in name:
                    param.requires_grad = False

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1024, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden // 2, 1),
            ) for _ in range(9)
        ])

    def forward(self, x):
        B, K, C, H, W = x.shape
        x = x.view(B * K, C, H, W)
        # gradient checkpointing: trade compute for memory
        f = torch.utils.checkpoint.checkpoint(self.backbone, x, use_reentrant=False)
        f = self.pool(f).flatten(1)
        f = f.view(B, K, 1024)
        logits = torch.stack([self.heads[k](f[:, k]) for k in range(9)], dim=1)  # (B, 9, 1)
        fused = logits.max(dim=1).values.squeeze(-1)  # (B,)
        return fused, logits


def train_one_epoch(model, loader, optimizer, crit, device, grad_accum=1, scaler=None):
    model.train()
    tot_loss = 0; corr = 0; n = 0
    optimizer.zero_grad()
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            logit, _ = model(x)
            loss = crit(logit, y) / grad_accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        tot_loss += loss.item() * grad_accum * x.size(0)
        pred = (torch.sigmoid(logit) >= 0.5).long()
        corr += (pred == y.long()).sum().item()
        n += x.size(0)
        if (i + 1) % grad_accum == 0 or (i + 1) == len(loader):
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
    return tot_loss / n, corr / n * 100


@torch.no_grad()
def evaluate(model, loader, device, tta=False, use_amp=False):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            if tta:
                logits_list = []
                logit, _ = model(x)
                logits_list.append(logit)
                x_flip = torch.flip(x, dims=[-1])
                logit_flip, _ = model(x_flip)
                logits_list.append(logit_flip)
                logit = torch.stack(logits_list).mean(0)
            else:
                logit, _ = model(x)
        pred = (torch.sigmoid(logit) >= 0.5).long()
        preds.extend(pred.cpu().numpy())
        trues.extend(y.cpu().numpy())
    preds = np.array(preds); trues = np.array(trues)
    acc = (preds == trues).mean() * 100
    kappa = metrics.cohen_kappa_score(trues, preds)
    return acc, kappa, preds, trues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="gradient accumulation steps (effective batch = batch * grad-accum)")
    ap.add_argument("--lr", type=float, default=1e-4, help="backbone LR")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="head LR")
    ap.add_argument("--device", default=None)
    ap.add_argument("--freeze-early", action="store_true", default=True, help="freeze early DenseNet blocks (only last block + heads trainable)")
    ap.add_argument("--tta", action="store_true", help="run TTA at eval")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Device: {device}  batch={args.batch}  grad_accum={args.grad_accum} (eff_batch={args.batch*args.grad_accum})  epochs={args.epochs}")

    # Splits
    tr_rows = load_split("train")
    va_rows = load_split("val")
    te_rows = load_split("test")

    # Try to load pre-cached sector crops (fast path)
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
    def load_crop_cache(split):
        path = os.path.join(cache_dir, f"sector_crops_{split}.pt")
        if os.path.exists(path):
            print(f"  loading crop cache: {path}")
            return torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        return None

    tr_cache = load_crop_cache("train")
    va_cache = load_crop_cache("val")
    te_cache = load_crop_cache("test")

    tr_ds = SectorImageDataset(tr_rows, augment=True, crop_cache=tr_cache)
    va_ds = SectorImageDataset(va_rows, augment=False, crop_cache=va_cache)
    te_ds = SectorImageDataset(te_rows, augment=False, crop_cache=te_cache)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)

    # Class balance
    ys = np.array([int(r["binary_label"]) for r in tr_rows])
    pos = ys.sum(); neg = len(ys) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=device, dtype=torch.float32)

    model = FineTuneMIL(freeze_early=args.freeze_early).to(device)
    # Differential LR
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_val_acc = 0.0; best_state = None; no_improve = 0; patience = 8
    for ep in range(1, args.epochs + 1):
        loss, tr_acc = train_one_epoch(model, tr_loader, opt, crit, device, args.grad_accum, scaler)
        sched.step()
        va_acc, va_kappa, _, _ = evaluate(model, va_loader, device, use_amp=use_amp)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        print(f"  ep {ep:2d}/{args.epochs}  loss={loss:.4f}  tr_acc={tr_acc:5.1f}%  val_acc={va_acc:5.1f}%  val_kappa={va_kappa:.4f}  best={best_val_acc:5.1f}%  noimp={no_improve}", flush=True)
        if no_improve >= patience:
            print("  early stop")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Test eval (with and without TTA)
    acc, kappa, preds, trues = evaluate(model, te_loader, device, tta=False, use_amp=use_amp)
    print(f"\n  TEST (no TTA): acc={acc:.2f}%  kappa={kappa:.4f}")
    if args.tta:
        acc_tta, kappa_tta, preds_tta, _ = evaluate(model, te_loader, device, tta=True, use_amp=use_amp)
        print(f"  TEST (TTA):    acc={acc_tta:.2f}%  kappa={kappa_tta:.4f}")
        preds = preds_tta; acc = acc_tta; kappa = kappa_tta

    print("  confusion:\n", metrics.confusion_matrix(trues, preds))

    # Save
    ckpt_path = os.path.join(MODELS_DIR, "finetune_mil.pt")
    torch.save({"state": model.state_dict(), "val_acc": best_val_acc}, ckpt_path)
    pred_path = os.path.join(RESULTS_DIR, "finetune_predictions.pt")
    torch.save({"y_true": trues, "preds": preds}, pred_path)
    print(f"  saved {ckpt_path} and {pred_path}")


if __name__ == "__main__":
    main()
PY