"""Three parity plots in the 600-sample paper style (green dots, gray dashed
diagonal, R2/MAE/RMSE/n box), font size 22, dpi 500. n is annotated."""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out")
df = pd.read_csv(os.path.join(OUT, "test_predictions.csv"))
M = json.load(open(os.path.join(OUT, "metrics.json")))
N_TEST = len(df)                                  # 2035
# 80/10/10 split actually used in train.py (seed 42)
N_TOTAL = M["_meta"]["n_test"] if False else 20353
N_TRAIN = N_TOTAL - 2 * int(0.1 * N_TOTAL)        # 16283

FS = 22
plt.rcParams.update({"font.size": FS, "axes.linewidth": 1.2,
                     "font.family": "DejaVu Sans"})
GREEN = "#7cbf86"

# title label, DFT-axis label, GNN-axis label, unit-in-brackets
SPEC = {
    "bandgap": ("band gap", "DFT band gap", "GNN predicted", "eV"),
    "pld":     ("PLD",       "DFT PLD",      "GNN predicted", "Å"),
    "vf":      ("void fraction", "DFT void fraction", "GNN predicted", ""),
}

for t, (title, xlab, ylab, unit) in SPEC.items():
    yt = df[f"{t}_true"].values; yp = df[f"{t}_pred"].values
    ub = f" [{unit}]" if unit else ""
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    ax.scatter(yt, yp, s=26, alpha=0.45, edgecolors="none", color=GREEN)
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
    pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
            ls="--", lw=1.6, color="0.4")
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(f"{xlab}{ub}", fontsize=FS)
    ax.set_ylabel(f"{ylab}{ub}", fontsize=FS)
    ax.set_title(f"CGCNN — QMOF {title}", fontsize=FS)
    ax.tick_params(labelsize=FS, width=1.2, length=5)
    uu = f" {unit}" if unit else ""
    txt = (f"$R^2$ = {M[t]['R2']:.3f}\n"
           f"MAE = {M[t]['MAE']:.3f}{uu}\n"
           f"RMSE = {M[t]['RMSE']:.3f}{uu}\n"
           f"$n_{{train}}$ = {N_TRAIN}\n$n_{{test}}$ = {N_TEST}")
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=FS,
            va="top", ha="left")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fp = os.path.join(OUT, f"parity_{t}.png")
    fig.savefig(fp, dpi=500); plt.close(fig)
    print("wrote", fp)
