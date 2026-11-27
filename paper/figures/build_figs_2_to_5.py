import os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = "/home/faraz/Projects/adip/paper/figures"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.8,
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
    "text.color": "#111827",
})

NAVY = "#1E3A5F"
HOT  = "#C2410C"
ORG  = "#EA580C"
GRAY = "#94A3B8"
DARK = "#334155"

# --- FIG 2: Copy & save PDF+PNG of Naive vs Unmasked ETDRS Audit ---
img2 = Image.open("/home/faraz/Projects/adip/Finalized Approach/outputs/etdrs_grid_audit_visual.png").convert("RGB")
img2.save(os.path.join(OUT, "fig2_etdrs_audit.png"), dpi=(300, 300))
img2.save(os.path.join(OUT, "fig2_etdrs_audit.pdf"), resolution=300.0)

# --- FIG 3: Cross-Dataset Landmark Localization Error (% FOV radius) ---
fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
datasets = ["IDRiD C Test\n(In-Domain)", "GAMMA\n(Zero-Shot)", "REFUGE2\n(Zero-Shot)"]
fovea_err = [3.09, 2.98, np.nan]
od_err    = [1.90, 2.13, 2.42]

x = np.arange(len(datasets))
w = 0.34

b1 = ax.bar(x[:2] - w/2, fovea_err[:2], w, label="Fovea center error", color=HOT, edgecolor="none", zorder=3)
b2 = ax.bar(x[:2] + w/2, od_err[:2], w, label="Optic disc center error", color=NAVY, edgecolor="none", zorder=3)
b3 = ax.bar(x[2], od_err[2], w, color=NAVY, edgecolor="none", zorder=3)

ax.axhline(5.0, color="#64748b", linestyle="--", linewidth=0.9, zorder=2)
ax.text(2.42, 5.15, "5% FOV radius reference", ha="right", va="bottom", fontsize=8, color="#475569")

for bar in list(b1) + list(b2) + list(b3):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.14, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=9)
ax.set_ylabel("Mean error (% of FOV radius)", fontsize=9.5)
ax.set_ylim(0, 6.0)
ax.grid(axis="y", color="#e5e7eb", linewidth=0.6, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_landmark_localization.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig3_landmark_localization.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# --- FIG 4: External Zero-Shot Messidor-2 Double Dissociation ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

models = [
    "Frozen RGB CNN\n(Whole-Image)",
    "Fixed 3x3\n(No PosEmb)",
    "Fixed 3x3\n(+ PosEmb)",
    "Unmasked ETDRS\n(+ PosEmb)",
    "Polar ETDRS\n(+ PosEmb)"
]
any_dr = [0.6917, 0.7647, 0.7566, 0.7807, 0.7840]
ref_dr = [0.7587, 0.8331, 0.8294, 0.8503, 0.8541]

x = np.arange(len(models))
w = 0.35
bars_any = ax1.bar(x - w/2, any_dr, w, label="Any DR (External)", color=NAVY, zorder=3)
bars_ref = ax1.bar(x + w/2, ref_dr, w, label="Referable DR (External)", color=HOT, zorder=3)

for bar in list(bars_any) + list(bars_ref):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=8)
ax1.set_ylabel("External Messidor-2 AUROC (n = 1,744)", fontsize=9)
ax1.set_ylim(0.64, 0.895)
ax1.set_title("a   Zero-shot external generalization (Messidor-2)", loc="left", fontsize=9.5, fontweight="bold", pad=8)
ax1.grid(axis="y", color="#e5e7eb", linewidth=0.6, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False, loc="upper left", fontsize=8)

# Panel b: Paired Delta AUROC vs Fixed 3x3 (5,000-draw bootstrap 95% CI)
labels_b = [
    "Fixed 3x3 + PosEmb\n(Any DR)",
    "Fixed 3x3 + PosEmb\n(Ref DR)",
    "Polar ETDRS + PosEmb\n(Any DR)",
    "Polar ETDRS + PosEmb\n(Ref DR)"
]
deltas = [-0.0081, -0.0037, +0.0194, +0.0210]
# Exact verified 95% CIs for Polar ETDRS + PosEmb: [+0.0057, +0.0335] and [+0.0067, +0.0354]
ci_low  = [0.0060, 0.0055, 0.0194 - 0.0057, 0.0210 - 0.0067]
ci_high = [0.0060, 0.0055, 0.0335 - 0.0194, 0.0354 - 0.0210]
colors_b = ["#64748b", "#64748b", HOT, HOT]

y = np.arange(len(labels_b))
ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=0.9, zorder=2)
for i in range(len(labels_b)):
    ax2.errorbar(deltas[i], y[i], xerr=[[ci_low[i]], [ci_high[i]]],
                 fmt="o", color=colors_b[i], ecolor=colors_b[i],
                 elinewidth=1.8, capsize=3.5, markersize=6, zorder=4)
    sign = "+" if deltas[i] > 0 else ""
    offset = 0.0025 if deltas[i] > 0 else -0.0025
    ha = "left" if deltas[i] > 0 else "right"
    ax2.text(deltas[i] + (ci_high[i] + 0.002 if deltas[i] > 0 else -(ci_low[i] + 0.002)),
             y[i], f"{sign}{deltas[i]:.4f}", va="center", ha=ha, fontsize=8, fontweight="bold", color=colors_b[i])

ax2.set_yticks(y)
ax2.set_yticklabels(labels_b, fontsize=8)
ax2.set_xlabel(r"$\Delta$ AUROC vs. Fixed $3\times 3$ (95% bootstrap CI)", fontsize=8.8)
ax2.set_xlim(-0.028, 0.048)
ax2.set_title("b   Double dissociation of position embeddings", loc="left", fontsize=9.5, fontweight="bold", pad=8)
ax2.grid(axis="x", color="#e5e7eb", linewidth=0.6, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(OUT, "fig4_double_dissociation.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig4_double_dissociation.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# --- FIG 5: Copy & save PDF+PNG of Zero-Shot IDRiD Lesion Localization Proof ---
img5 = Image.open("/home/faraz/Projects/adip/Finalized Approach/outputs/etdrs_grid_fix/idrid_lesion_visual_proof.png").convert("RGB")
img5.save(os.path.join(OUT, "fig5_idrid_lesion_proof.png"), dpi=(300, 300))
img5.save(os.path.join(OUT, "fig5_idrid_lesion_proof.pdf"), resolution=300.0)

print("Generated Figs. 2, 3, 4, and 5 (PDF + 300 DPI PNG) in", OUT)
