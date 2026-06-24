"""
QMOF band-gap GNN — Step 3 : figures
====================================
Produces four separate, publication-quality figures (each its own file,
22-pt fonts, 500 DPI) from the training outputs of 02_train_gnn.py:

  fig_a_parity.png       (a) predicted vs DFT band gap on the test set
  fig_b_loss.png         (b) training / validation loss curves
  fig_c_mae.png          (c) validation MAE vs epoch
  fig_d_distribution.png (d) band-gap distribution (true vs predicted, test set)

Reads : results/history.csv , results/test_predictions.csv , results/metrics.json
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(BASE, "results")
DPI  = 500
FS   = 22

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS,
    "axes.facecolor": "white", "figure.facecolor": "white",
    "xtick.labelsize": FS, "ytick.labelsize": FS,
    "axes.linewidth": 1.1, "svg.fonttype": "none",
})

hist  = pd.read_csv(os.path.join(RES, "history.csv"))
pred  = pd.read_csv(os.path.join(RES, "test_predictions.csv"))
with open(os.path.join(RES, "metrics.json")) as f:
    M = json.load(f)

# refined, muted "high-end journal" palette
C_TR, C_VA, C_PT = "#4C72B0", "#DD8452", "#55A868"


def frame(ax, grid=None):
    """Journal frame: full four-side border, faint optional grid."""
    ax.set_facecolor("white")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_edgecolor("#333333"); ax.spines[s].set_linewidth(1.1)
    if grid:
        ax.grid(True, axis=grid, color="#E6E6E6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FS, direction="out", width=1.1, length=5,
                   colors="#333333", top=False, right=False)


def save(fig, name):
    fig.tight_layout()
    out = os.path.join(RES, name)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Saved:", out)


# ─── (a) parity ──────────────────────────────────────────────────────────────
yt, yp = pred["y_true"].values, pred["y_pred"].values
lim = [min(yt.min(), yp.min()) - 0.3, max(yt.max(), yp.max()) + 0.3]
fig, ax = plt.subplots(figsize=(7.5, 7))
frame(ax, grid=None)
ax.plot(lim, lim, "--", color="#999999", lw=1.4, zorder=2)
ax.scatter(yt, yp, c=C_PT, s=32, alpha=0.45, edgecolors="white",
           linewidths=0.3, zorder=3, rasterized=True)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("DFT band gap [eV]", fontsize=FS)
ax.set_ylabel("GNN predicted [eV]", fontsize=FS)
ax.set_title("CGCNN — QMOF band gap", fontsize=FS)
ax.text(0.05, 0.95,
        f"$R^2$ = {M['test_r2']:.3f}\nMAE = {M['test_mae']:.3f} eV\n"
        f"RMSE = {M['test_rmse']:.3f} eV\n$n$ = {M['n_test']}",
        transform=ax.transAxes, fontsize=FS - 2, va="top", ha="left",
        linespacing=1.5)
save(fig, "fig_a_parity.png")

# ─── (b) loss curves ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6.5))
frame(ax, grid="y")
ax.plot(hist["epoch"], hist["train_loss"], color=C_TR, lw=2.6, label="train")
ax.plot(hist["epoch"], hist["val_loss"],   color=C_VA, lw=2.6, label="validation")
ax.set_xlabel("Epoch", fontsize=FS)
ax.set_ylabel("Huber loss", fontsize=FS)
ax.set_title("Training / validation loss", fontsize=FS)
ax.legend(fontsize=FS - 2, frameon=False)
save(fig, "fig_b_loss.png")

# ─── (c) val MAE ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6.5))
frame(ax, grid="y")
ax.plot(hist["epoch"], hist["train_mae"], color=C_TR, lw=2.6, label="train")
ax.plot(hist["epoch"], hist["val_mae"],   color=C_VA, lw=2.6, label="validation")
best = hist.loc[hist["val_mae"].idxmin()]
ax.scatter([best["epoch"]], [best["val_mae"]], color="#333333", zorder=5, s=80)
ax.annotate(f"best val MAE\n{best['val_mae']:.3f} eV",
            (best["epoch"], best["val_mae"]),
            textcoords="offset points", xytext=(10, 34), fontsize=FS - 4,
            arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))
ax.set_xlabel("Epoch", fontsize=FS)
ax.set_ylabel("MAE [eV]", fontsize=FS)
ax.set_title("Mean absolute error", fontsize=FS)
ax.legend(fontsize=FS - 2, frameon=False)
save(fig, "fig_c_mae.png")

# ─── (d) band-gap distribution ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6.5))
frame(ax, grid="y")
bins = np.linspace(lim[0], lim[1], 40)
ax.hist(yt, bins=bins, color=C_TR, alpha=0.55, label="DFT (true)", edgecolor="white")
ax.hist(yp, bins=bins, color=C_VA, alpha=0.55, label="GNN (pred)", edgecolor="white")
ax.set_xlabel("Band gap [eV]", fontsize=FS)
ax.set_ylabel("Count", fontsize=FS)
ax.set_title("Band-gap distribution (test set)", fontsize=FS)
ax.legend(fontsize=FS - 2, frameon=False)
save(fig, "fig_d_distribution.png")

print("\nAll four figures written to", RES)
