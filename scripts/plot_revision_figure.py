"""Redraw fig_revision_models_auc.png from the saved per-split results (no re-fitting).
Usage: python plot_revision_figure.py C:\\diabetic\\DR_v2\\revision\\features_17"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = Path(sys.argv[1])
rep = pd.read_csv(d / "rev_repeated_cv_all_splits.csv")
REF = "LR-band (MA bands)"
order = list(rep.groupby("Model").ROC_AUC.mean().sort_values().index)
fig, ax = plt.subplots(figsize=(7.5, 6.2))
bp = ax.boxplot([rep[rep.Model == m].ROC_AUC for m in order], vert=False, patch_artist=True, widths=0.6,
                medianprops={"color": "black"})
for patch, m in zip(bp["boxes"], order):
    patch.set_facecolor("#c0504d" if m == REF else "#2a6f97" if ("XGBoost" in m or "LightGBM" in m) else "#8aa9c1")
ax.set_yticks(range(1, len(order) + 1), order, fontsize=8.5)
ax.set_xlabel("ROC-AUC per test fold")
n = rep[rep.Model == REF].shape[0]
ax.set_title(f"ROC-AUC across {n} test folds (17 features)\n"
             "red = LR-band (reference); dark blue = tree ensembles; light blue = other models", fontsize=9.5)
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
(d / "figures").mkdir(exist_ok=True)
fig.savefig(d / "figures" / "fig_revision_models_auc.png", dpi=300, bbox_inches="tight", facecolor="white")
print("saved", d / "figures" / "fig_revision_models_auc.png")
