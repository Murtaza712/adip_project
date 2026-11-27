"""Compare regional pooling on APTOS development images using the project's CUDA environment.
Run with the repository as the working directory. Results are written beside this script.
"""
from collections import defaultdict
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

root = Path.cwd()
out = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "04_Novel_Contribution_RegionPanel/code"))
from run_optionA_highres import GlobalLocalMaxPoolMIL
from etdrs_grid import SECTOR_NAMES

device = torch.device("cuda")
assert torch.cuda.is_available()
print("GPU", torch.cuda.get_device_name(device), flush=True)
src = root / "Finalized Approach/outputs/region_panel"
cache = torch.load(src/"aptos_features.pt", weights_only=True, map_location="cpu")
data = [cache[k] for k in ("train", "val")]
del cache
ids = [s for split in data for s in split["ids"]]
stage = torch.cat([split["stage"] for split in data]).numpy()
y = torch.cat([split["y"] for split in data]).float().to(device)
assert len(set(ids)) == len(ids) == 2929
assert np.array_equal(y.cpu().numpy(), stage > 0)

def dual(stream):
    return torch.cat([torch.cat([split[f"rgb_{stream}"], split[f"bg_{stream}"]], dim=-1)
                      for split in data]).float().to(device)

local, whole = dual("sec"), dual("glob")
del data
paths = root / "dataset/Aptos-original/archive/aptos2019-blindness-detection/train_images"
sizes = defaultdict(list)
for i, scan_id in enumerate(ids):
    sizes[(paths / f"{scan_id}.png").stat().st_size].append(i)
groups = np.array(ids, dtype=object)
for indices in sizes.values():
    if len(indices) < 2:
        continue
    for i in indices:
        with (paths / f"{ids[i]}.png").open("rb") as handle:
            groups[i] = hashlib.file_digest(handle, "sha256").hexdigest()

class AlternativePool(GlobalLocalMaxPoolMIL):
    def __init__(self, method):
        super().__init__(2048, 2048)
        self.method = method
        if method == "attention":
            self.attention = nn.Linear(256, 1)

    def forward(self, crops, global_view):
        encoded = self.sec_enc(self.sec_norm(crops))
        if self.method == "mean":
            pooled = encoded.mean(1)
        else:
            weight = self.attention(encoded).softmax(dim=1)
            pooled = (weight * encoded).sum(dim=1)
        w = self.alpha.sigmoid()
        global_score = self.glob_cls(self.glob_enc(self.glob_norm(global_view)))
        return ((1 - w) * global_score + w * self.sec_cls(pooled)).squeeze(-1), None

def fit(method, seed, train, select):
    torch.manual_seed(seed)
    if method == "max":
        model = GlobalLocalMaxPoolMIL(2048, 2048).to(device)
    else:
        model = AlternativePool(method).to(device)
    torch.manual_seed(seed + 1000)
    order_rng = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    labels = y[train]
    train_local, train_whole = local[train], whole[train]
    select_local, select_whole, select_y = local[select], whole[select], y[select]
    pos = labels.sum()
    objective = nn.BCEWithLogitsLoss(pos_weight=(len(labels) - pos) / pos)
    best = (-1, -float("inf"))
    for epoch in range(40):
        model.train()
        for b in torch.randperm(len(train), device=device, generator=order_rng).split(64):
            opt.zero_grad(set_to_none=True)
            objective(model(train_local[b], train_whole[b])[0], labels[b]).backward()
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            p = model(select_local, select_whole)[0].sigmoid()
            rank = (int((p.ge(.5) == select_y).sum()), -float(nn.functional.binary_cross_entropy(p, select_y)))
        if rank > best:
            best = rank
            checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    return model.eval()

all_sectors = list(range(9))
keep = {f"without_{label}": [j for j in all_sectors if j != i] for i, label in enumerate(SECTOR_NAMES)}
keep.update(without_inner_ring=[0,5,6,7,8], without_outer_ring=[0,1,2,3,4])
@torch.inference_mode()
def predict(model, method, indices):
    crops, full = local[indices], whole[indices]
    scores = {"full": model(crops, full)[0].sigmoid().cpu().numpy()}
    if method == "max":
        for name, subset in keep.items():
            scores[name] = model(crops[:, subset], full)[0].sigmoid().cpu().numpy()
    return scores

folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=351)
results = []
for fold, (development, held) in enumerate(folds.split(ids, stage, groups)):
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=452 + fold)
    fit_part, select_part = next(inner.split(development, stage[development], groups[development]))
    training, selection = development[fit_part], development[select_part]
    assert set(groups[training]).isdisjoint(groups[selection])
    assert set(groups[development]).isdisjoint(groups[held])
    result = pd.DataFrame({"scan_id": np.array(ids)[held], "grade": stage[held],
                           "group": groups[held], "fold": fold + 1})
    print(f"Fold {fold + 1}: train {len(training)}, checkpoint selection {len(selection)}, held {len(held)}", flush=True)
    for method in ["max", "mean", "attention"]:
        across = defaultdict(list)
        for seed in [7, 13, 21]:
            model = fit(method, seed, training, selection)
            for name, scores in predict(model, method, held).items():
                across[name].append(scores)
        for name, runs in across.items():
            result[f"{method}_{name}"] = np.mean(runs, axis=0)
        correct = (result[f"{method}_full"].ge(.5) == result.grade.gt(0)).sum()
        print(f"Fold {fold + 1} {method}: {correct}/{len(result)}", flush=True)
    results.append(result)
    result.to_csv(out / f"fold{fold + 1}.csv", index=False)
df = pd.concat(results, ignore_index=True)
assert len(df) == df.scan_id.nunique() == len(ids)
assert df.groupby("group").fold.nunique().max() == 1
truth = df.grade.gt(0)
base_correct = df.max_full.ge(.5).eq(truth)
summary = []
group_idx = pd.factorize(df.group)[0]
group_sizes = np.bincount(group_idx)
for column in df.columns[4:]:
    pred = df[column].ge(.5)
    correct = pred.eq(truth)
    lost = base_correct & ~correct
    fixed = ~base_correct & correct
    group_delta = np.bincount(group_idx, weights=correct.astype(int) - base_correct.astype(int))
    rng = np.random.default_rng(351)
    deltas = []
    for _ in range(50):
        sampled = rng.integers(0, len(group_sizes), (100,len(group_sizes)))
        deltas.extend(100 * group_delta[sampled].sum(1) / group_sizes[sampled].sum(1))
    bounds = np.quantile(deltas, [.025,.975])
    summary.append(dict(model=column, correct=int(correct.sum()), n=len(df), accuracy=100*correct.mean(),
                        auroc=roc_auc_score(truth, df[column]), lost=int(lost.sum()), fixed=int(fixed.sum()),
                        delta_pp=100*(correct.mean()-base_correct.mean()), ci_low=bounds[0], ci_high=bounds[1],
                        false_positive=int((pred & ~truth).sum()), false_negative=int((~pred & truth).sum()),
                        mild_missed=int((~pred & df.grade.eq(1)).sum()),
                        absolute_probability_change=(df[column] - df.max_full).abs().mean()))
s = pd.DataFrame(summary)
df.to_csv(out / "development_predictions.csv", index=False)
s.to_csv(out / "summary.csv", index=False)
print(s.round(4).to_string(index=False), flush=True)
