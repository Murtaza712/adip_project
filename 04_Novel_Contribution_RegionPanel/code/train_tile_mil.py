"""
train_tile_mil.py
=================
Controlled test of the "tiny lesions are lost in 224px sector crops" hypothesis.
Three variants, identical training code, 5 seeds each, model selected on VAL only:
  global : low-res full-image DenseNet feature only            (CNN baseline)
  tile   : native-res 6x6 tile bag (max + gated attention)
  both   : tile bag + global feature
Reports test acc mean/std over seeds, the seed-ensemble, and how many of the
19 scans that all earlier models got wrong are fixed.
"""
import os, sys, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_DIR = os.path.dirname(CODE_DIR)
ROOT = os.path.dirname(PANEL_DIR)
MODELS = os.path.join(PANEL_DIR, "models")
RESULTS = os.path.join(PANEL_DIR, "results")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HARD19 = ['259d30f693b6', '82ac8463fadd', '545df1bbcd61', '2221cf5c7935', 'da6389d129aa', '253e96488cfb',
          'b35cad8fe2d7', '735836b1ffa6', 'e26d8718ca58', '7ad0c4975890', 'eed4afc8ec83', 'ae5d31979f19',
          'e150935f66a6', 'f066db7a2efe', 'd7e5fe5245e0', 'e1ab92228e60', 'cb02bb47fdc5', '144a1a426137',
          '38e0e28d35d3']


def load():
    apt = torch.load(os.path.join(ROOT, "02_Paper_Replication_Zedadra2025", "models", "aptos_densenet_features.pt"),
                     weights_only=False, map_location="cpu")
    out = {}
    for sp in ["train", "val", "test"]:
        t = torch.load(os.path.join(MODELS, f"tile_features_{sp}.pt"), weights_only=False, map_location="cpu")
        g_ids = list(apt[f"{sp}_ids"])
        pos = {k: i for i, k in enumerate(g_ids)}
        order = [pos[i] for i in t["ids"]]
        g = torch.as_tensor(apt[f"{sp}_feats"]).float()[order]
        assert (np.asarray(apt[f"{sp}_b_lbls"])[order] == t["y"].numpy()).all()
        out[sp] = dict(tiles=t["feats"], mask=t["mask"], glob=g, y=t["y"].float(), ids=t["ids"])
    return out


class MIL(nn.Module):
    def __init__(self, use_tile, use_glob, d=1024, h=256, p=0.3):
        super().__init__()
        self.use_tile, self.use_glob = use_tile, use_glob
        if use_tile:
            self.tn = nn.LayerNorm(d)
            self.te = nn.Sequential(nn.Dropout(p), nn.Linear(d, h), nn.GELU())
            self.av = nn.Linear(h, 128); self.au = nn.Linear(h, 128); self.aw = nn.Linear(128, 1)
        if use_glob:
            self.gn = nn.LayerNorm(d)
            self.ge = nn.Sequential(nn.Dropout(p), nn.Linear(d, h), nn.GELU())
        n = (2 * h if use_tile else 0) + (h if use_glob else 0)
        self.head = nn.Sequential(nn.Dropout(p * 0.5), nn.Linear(n, 1))

    def forward(self, tiles, mask, glob):
        z = []
        if self.use_tile:
            x = self.te(self.tn(tiles.float()))                              # (B,T,H)
            zmax = x.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
            a = self.aw(torch.tanh(self.av(x)) * torch.sigmoid(self.au(x))).squeeze(-1)
            a = torch.softmax(a.masked_fill(~mask, -1e4), 1)
            z += [zmax, (a.unsqueeze(-1) * x).sum(1)]
        if self.use_glob:
            z.append(self.ge(self.gn(glob)))
        return self.head(torch.cat(z, -1)).squeeze(-1)


def predict(m, d):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(d["tiles"].to(dev), d["mask"].to(dev), d["glob"].to(dev))).cpu().numpy()


def run(name, use_tile, use_glob, D, seeds=(7, 13, 21, 42, 99), epochs=40):
    tr = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in D["train"].items()}
    ytr = D["train"]["y"].numpy()
    pw = torch.tensor((len(ytr) - ytr.sum()) / ytr.sum(), device=dev, dtype=torch.float32)
    va_y = D["val"]["y"].numpy(); te_y = D["test"]["y"].numpy()
    te_probs, accs = [], []
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
        m = MIL(use_tile, use_glob).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        best, state = (-1, 9), None
        N = len(ytr)
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(N, device=dev)
            for i in range(0, N, 64):
                b = perm[i:i + 64]
                opt.zero_grad()
                loss = crit(m(tr["tiles"][b], tr["mask"][b], tr["glob"][b]), tr["y"][b])
                loss.backward(); opt.step()
            sch.step()
            pv = predict(m, D["val"])
            vacc = ((pv >= 0.5) == va_y).mean()
            vloss = F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(va_y)).item()
            if (vacc, -vloss) > (best[0], -best[1]):
                best = (vacc, vloss); state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(state)
        p = predict(m, D["test"])
        te_probs.append(p)
        accs.append(((p >= 0.5) == te_y).mean() * 100)
    accs = np.array(accs)
    ens = np.mean(te_probs, 0)
    ens_pred = (ens >= 0.5).astype(int)
    ens_acc = (ens_pred == te_y).mean() * 100
    ids = D["test"]["ids"]
    hard_idx = [ids.index(h) for h in HARD19]
    fixed = int(sum(ens_pred[i] == te_y[i] for i in hard_idx))
    print(f"{name:7s} per-seed: {np.round(accs, 2)}  mean={accs.mean():.2f}±{accs.std():.2f}  "
          f"ens={ens_acc:.2f}% ({int((ens_pred != te_y).sum())} err, kappa={metrics.cohen_kappa_score(te_y, ens_pred):.4f})  "
          f"hard19 fixed={fixed}/19", flush=True)
    return ens, accs


if __name__ == "__main__":
    D = load()
    print("tiles/img (test): %.1f" % D["test"]["mask"].float().sum(1).mean())
    res = {}
    for name, ut, ug in [("global", False, True), ("tile", True, False), ("both", True, True)]:
        res[name] = run(name, ut, ug, D)
    torch.save({k: {"ens_probs": v[0], "accs": v[1]} for k, v in res.items()},
               os.path.join(RESULTS, "tile_mil_results.pt"))
