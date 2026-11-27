"""Paired comparisons from the development predictions created by pooling_diagnostic.py."""
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
scores = pd.read_csv(folder / "development_predictions.csv", dtype={"scan_id": str})
truth = scores.grade.ge(1)
calls = scores[["max_full", "mean_full", "attention_full"]].ge(.50)
correct = calls.eq(truth, axis=0)
max_correct = correct.max_full
all_wrong = ~correct.any(axis=1)
print("Errors:", (~correct).sum().to_dict())
print("Shared by all three:", all_wrong.sum(), "grades:", scores.loc[all_wrong, "grade"].value_counts().sort_index().to_dict())
print("Grade totals:", scores.grade.value_counts().sort_index().to_dict())

def group_sign_pvalue(candidate):
    delta = candidate.astype(int) - max_correct.astype(int)
    totals = delta.groupby(scores.group).sum()
    weights = totals[totals.ne(0)].abs().to_numpy()
    # Distribution of signed group sums under independent sign flips within the paired comparison.
    mass = np.ones(1)
    for weight in weights:
        new = np.zeros(len(mass) + 2 * weight)
        new[:-2 * weight] += .5 * mass
        new[2 * weight:] += .5 * mass
        mass = new
    grid = np.arange(len(mass)) - weights.sum()
    return mass[np.abs(grid) >= abs(totals.sum())].sum()

names = [c for c in scores if c.startswith("max_without_") and not c.endswith("_ring")]
raw = pd.Series({name: group_sign_pvalue(scores[name].ge(.5).eq(truth)) for name in names}).sort_values()
adj = np.minimum(1, np.maximum.accumulate(raw.to_numpy() * np.arange(len(raw), 0, -1)))
result = pd.DataFrame({"paired_group_p": raw, "holm_adjusted_p": adj})
print(result.round(4).to_string())
result.rename_axis("model").to_csv(folder / "single_sector_comparisons.csv")
