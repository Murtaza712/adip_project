"""
gatv2_etdrs_mil.py
==================
Intact Whole-Eye Heterogeneous GATv2 + ETDRS 9-Sector MIL Classifier.

Architecture:
1. 2-Layer GATv2Conv over the intact vessel + lesion graph (cross-sector message passing).
2. ETDRS Sector-Wise Readout: pools node embeddings within each sector {0..8}
   into a (Batch, 9, H) tensor (masked cleanly when a sector has 0 nodes).
3. Per-sector risk head -> (Batch, 9, C) sector logits.
4. MIL Pooling across the 9 sectors:
   - `max`:       Eye is positive if ANY ETDRS sector shows strong DR pathology.
   - `mean`:      Average across populated sectors.
   - `attention`: Gated attention weights across the 9 sectors (Ilse et al., 2018).
5. Optional fusion with the 7-D global DIP biomarkers (VD, VLD, Df, MA, EX, tau).

Usage (run yourself after inspecting the theory in Notebook 03):
    .venv/bin/python 05_Novel_Contribution_ETDRS_VasculoGNN/code/gatv2_etdrs_mil.py \
        --pool max --epochs 40 --lr 2e-3
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.loader import DataLoader
from sklearn import metrics

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(CODE_DIR)
MODELS_DIR = os.path.join(MODULE_DIR, "models")
RESULTS_DIR = os.path.join(MODULE_DIR, "results")


class ETDRSVasculoGATv2MIL(nn.Module):
    """GATv2 over intact retinal graph followed by 9-sector ETDRS MIL pooling."""

    def __init__(
        self,
        in_channels: int = 11,
        edge_dim: int = 5,
        hidden_dim: int = 32,
        global_dim: int = 7,
        num_classes: int = 2,
        heads: int = 4,
        pool: str = "max",
        use_biomarkers: bool = True,
        dropout: float = 0.25,
    ):
        super().__init__()
        assert pool in {"max", "mean", "attention"}
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.pool = pool
        self.use_biomarkers = use_biomarkers

        self.node_in = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, concat=True)
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=edge_dim, concat=False)
        self.norm1 = nn.LayerNorm(hidden_dim * heads)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # Each of the 9 ETDRS sectors produces its own embedding & sector-level logits
        self.sector_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.sector_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        if pool == "attention":
            self.att_v = nn.Linear(hidden_dim, 32)
            self.att_u = nn.Linear(hidden_dim, 32)
            self.att_w = nn.Linear(32, 1)

        if use_biomarkers:
            self.bio_mlp = nn.Sequential(
                nn.BatchNorm1d(global_dim),
                nn.Linear(global_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_classes),
            )
            self.fusion_alpha = nn.Parameter(torch.tensor(0.0))

    def _pool_by_sector(self, node_emb: torch.Tensor, sector_id: torch.Tensor, batch: torch.Tensor):
        """Aggregate node embeddings into (B, 9, 2*H) using mean + max per ETDRS sector."""
        B = int(batch.max().item()) + 1
        H = node_emb.size(1)
        device = node_emb.device

        # Flatten (graph_idx, sector_idx) into a single bucket id in [0, 9*B)
        bucket = batch * 9 + sector_id.clamp(0, 8)
        num_buckets = B * 9

        counts = torch.zeros(num_buckets, device=device)
        counts.scatter_add_(0, bucket, torch.ones(node_emb.size(0), device=device))

        sums = torch.zeros(num_buckets, H, device=device)
        sums.scatter_add_(0, bucket.unsqueeze(1).expand(-1, H), node_emb)
        mean_sec = sums / counts.clamp(min=1.0).unsqueeze(1)

        # Max pool per sector bucket (PyTorch >= 2.0 scatter_reduce_)
        max_sec = torch.full((num_buckets, H), -1e9, device=device)
        max_sec.scatter_reduce_(0, bucket.unsqueeze(1).expand(-1, H), node_emb, reduce="amax", include_self=True)
        present = (counts > 0).view(B, 9)
        max_sec = torch.where(counts.unsqueeze(1) > 0, max_sec, torch.zeros_like(max_sec))

        sec_feat = torch.cat([mean_sec, max_sec], dim=-1).view(B, 9, 2 * H)
        return self.sector_proj(sec_feat), present

    def forward(self, data, return_details: bool = False):
        x = self.node_in(data.x)
        x = F.gelu(self.norm1(self.conv1(x, data.edge_index, edge_attr=data.edge_attr)))
        x = self.dropout(x)

        if return_details:
            x, (edge_idx_att, alpha_att) = self.conv2(
                x, data.edge_index, edge_attr=data.edge_attr, return_attention_weights=True
            )
        else:
            x = self.conv2(x, data.edge_index, edge_attr=data.edge_attr)
        x = F.gelu(self.norm2(x))

        sec_emb, sec_present = self._pool_by_sector(x, data.sector_id, data.batch)
        sec_logits = self.sector_head(sec_emb)  # (B, 9, C)

        # Mask empty sectors (e.g., avascular healthy fovea) so they don't distort pooling
        if self.pool == "max":
            masked_logits = sec_logits.masked_fill(~sec_present.unsqueeze(-1), -1e9)
            graph_logits = masked_logits.max(dim=1).values
            sec_weights = None
        elif self.pool == "mean":
            mask_f = sec_present.unsqueeze(-1).float()
            graph_logits = (sec_logits * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            sec_weights = mask_f.squeeze(-1) / mask_f.sum(dim=1).clamp(min=1.0)
        else:  # gated attention MIL
            raw_a = self.att_w(torch.tanh(self.att_v(sec_emb)) * torch.sigmoid(self.att_u(sec_emb))).squeeze(-1)
            raw_a = raw_a.masked_fill(~sec_present, -1e9)
            sec_weights = F.softmax(raw_a, dim=1)
            bag_emb = torch.sum(sec_weights.unsqueeze(-1) * sec_emb, dim=1)
            graph_logits = self.sector_head(bag_emb)

        if self.use_biomarkers:
            bio = data.global_biomarkers
            if bio.dim() == 1:
                bio = bio.unsqueeze(0)
            elif bio.dim() == 3:
                bio = bio.squeeze(1)
            bio_logits = self.bio_mlp(bio)
            w = torch.sigmoid(self.fusion_alpha)
            logits = (1.0 - w) * graph_logits + w * bio_logits
        else:
            logits = graph_logits

        if return_details:
            return logits, sec_logits, sec_weights, sec_present, edge_idx_att, alpha_att
        return logits


@torch.no_grad()
def evaluate(model, loader, task: str = "binary"):
    model.eval()
    all_probs, all_preds, all_true = [], [], []
    for batch in loader:
        y = batch.y if task == "binary" else batch.diagnosis
        logits = model(batch)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_true.append(y.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    acc = metrics.accuracy_score(y_true, y_pred) * 100.0
    kappa = metrics.cohen_kappa_score(y_true, y_pred, weights="quadratic" if task == "multiclass" else None)
    f1 = metrics.f1_score(y_true, y_pred, average="binary" if task == "binary" else "macro", zero_division=0)
    auc = metrics.roc_auc_score(y_true, y_prob[:, 1]) if task == "binary" else float("nan")
    return {"acc": acc, "kappa": kappa, "f1": f1, "auc": auc, "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}


def train_and_eval(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def _load(split):
        p = os.path.join(MODELS_DIR, f"etdrs_graphs_{split}_{args.target_size}.pt")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing cached graph split: {p}. Run cache_graph_dataset.py first.")
        return torch.load(p, weights_only=False)

    train_ds, val_ds, test_ds = _load("train"), _load("val"), _load("test")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    num_classes = 2 if args.task == "binary" else 5
    model = ETDRSVasculoGATv2MIL(
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        pool=args.pool,
        use_biomarkers=not args.no_biomarkers,
        dropout=args.dropout,
    )
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,} | pool={args.pool} | task={args.task}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            y = batch.y if args.task == "binary" else batch.diagnosis
            logits = model(batch)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
            total_n += batch.num_graphs
        scheduler.step()

        val_res = evaluate(model, val_loader, task=args.task)
        if val_res["acc"] > best_val_acc:
            best_val_acc = val_res["acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:2d}/{args.epochs} | Loss={total_loss/total_n:.4f} "
                f"| Val Acc={val_res['acc']:.2f}% | Val Kappa={val_res['kappa']:.4f} "
                f"(Best={best_val_acc:.2f}%)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_res = evaluate(model, test_loader, task=args.task)
    print(
        f"\n[TEST RESULTS | {time.time()-t0:.1f}s] "
        f"Acc={test_res['acc']:.2f}% | Kappa={test_res['kappa']:.4f} "
        f"| F1={test_res['f1']:.4f} | AUC={test_res['auc']:.4f}"
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ckpt = os.path.join(MODELS_DIR, f"etdrs_vasculogat_{args.task}_{args.pool}.pth")
    torch.save(model.state_dict(), ckpt)
    torch.save(test_res, os.path.join(RESULTS_DIR, f"test_preds_{args.task}_{args.pool}.pt"))
    print(f"[OK] Saved checkpoint -> {ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train ETDRS VasculoGATv2 MIL model.")
    p.add_argument("--target-size", type=int, default=1024)
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--pool", choices=["max", "mean", "attention"], default="max")
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--no-biomarkers", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    train_and_eval(p.parse_args())
