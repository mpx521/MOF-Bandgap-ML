"""
Figures for the multi-task CGCNN (4000 samples, test=600), matching the
single-target paper style (22-pt fonts, 500 DPI, same palette & frame):

  fig_a_parity_<target>.png   predicted vs DFT/Zeo++  (one per target, n=600)
  fig_b_loss.png              train / validation Huber loss vs epoch
  fig_c_mae_<target>.png      train / val MAE vs epoch (one per target)

Reads : results/history.csv , results/test_predictions.csv , results/metrics.json
"""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(BASE, "results")
DPI, FS = 500, 22

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS,
    "axes.facecolor": "white", "figure.facecolor": "white",
    "xtick.labelsize": FS, "ytick.labelsize": FS,
    "axes.linewidth": 1.1, "svg.fonttype": "none",
})
C_TR, C_VA, C_PT = "#4C72B0", "#DD8452", "#55A868"

TARGETS = ["bandgap", "pld", "vf"]
LABEL   = {"bandgap": "band gap", "pld": "PLD", "vf": "void fraction"}
UNIT    = {"bandgap": "eV", "pld": "Å", "vf": ""}

hist = pd.read_csv(os.path.join(RES, "history.csv"))
pred = pd.read_csv(os.path.join(RES, "test_predictions.csv"))
M    = json.load(open(os.path.join(RES, "metrics.json")))
N_TEST  = M["_meta"]["n_test"]                       # 600
N_TOTAL = M["_meta"]["n_total"]                      # 4000
# 70/15/15 split actually used (train_test_split, seed 42)
N_TRAIN = N_TOTAL - N_TEST - int(round(0.1765 * (N_TOTAL - N_TEST)))  # 2799

def frame(ax, grid=None):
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

# ─── (a) parity, one per target ──────────────────────────────────────────────
for t in TARGETS:
    yt, yp = pred[f"{t}_true"].values, pred[f"{t}_pred"].values
    u = UNIT[t]; ub = f" [{u}]" if u else ""
    pad = 0.04 * (max(yt.max(), yp.max()) - min(yt.min(), yp.min()))
    lim = [min(yt.min(), yp.min()) - pad, max(yt.max(), yp.max()) + pad]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    frame(ax)
    ax.plot(lim, lim, "--", color="#999999", lw=1.4, zorder=2)
    ax.scatter(yt, yp, c=C_PT, s=32, alpha=0.45, edgecolors="white",
               linewidths=0.3, zorder=3, rasterized=True)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"DFT/Zeo++ {LABEL[t]}{ub}", fontsize=FS)
    ax.set_ylabel(f"GNN predicted{ub}", fontsize=FS)
    ax.set_title(f"CGCNN — QMOF {LABEL[t]}", fontsize=FS)
    uu = f" {u}" if u else ""
    ax.text(0.05, 0.95,
            f"$R^2$ = {M[t]['test_r2']:.3f}\nMAE = {M[t]['test_mae']:.3f}{uu}\n"
            f"RMSE = {M[t]['test_rmse']:.3f}{uu}\n"
            f"$n_{{train}}$ = {N_TRAIN}\n$n_{{test}}$ = {N_TEST}",
            transform=ax.transAxes, fontsize=FS - 2, va="top", ha="left",
            linespacing=1.5)
    save(fig, f"fig_a_parity_{t}.png")

# ─── (b) Huber loss ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6.5))
frame(ax, grid="y")
ax.plot(hist["epoch"], hist["train_loss"], color=C_TR, lw=2.6, label="train")
ax.plot(hist["epoch"], hist["val_loss"],   color=C_VA, lw=2.6, label="validation")
ax.set_xlabel("Epoch", fontsize=FS)
ax.set_ylabel("Huber loss", fontsize=FS)
ax.set_title("Training / validation loss", fontsize=FS)
ax.legend(fontsize=FS - 2, frameon=False)
save(fig, "fig_b_loss.png")

# ─── (c) MAE vs epoch, one per target ────────────────────────────────────────
for t in TARGETS:
    u = UNIT[t]; ub = f" [{u}]" if u else ""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    frame(ax, grid="y")
    ax.plot(hist["epoch"], hist[f"train_mae_{t}"], color=C_TR, lw=2.6, label="train")
    ax.plot(hist["epoch"], hist[f"val_mae_{t}"],   color=C_VA, lw=2.6, label="validation")
    b = hist.loc[hist[f"val_mae_{t}"].idxmin()]
    ax.scatter([b["epoch"]], [b[f"val_mae_{t}"]], color="#333333", zorder=5, s=80)
    uu = f" {u}" if u else ""
    ax.annotate(f"best val MAE\n{b[f'val_mae_{t}']:.3f}{uu}",
                (b["epoch"], b[f"val_mae_{t}"]),
                textcoords="offset points", xytext=(10, 34), fontsize=FS - 4,
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))
    ax.set_xlabel("Epoch", fontsize=FS)
    ax.set_ylabel(f"MAE{ub}", fontsize=FS)
    ax.set_title(f"Mean absolute error — {LABEL[t]}", fontsize=FS)
    ax.legend(fontsize=FS - 2, frameon=False)
    save(fig, f"fig_c_mae_{t}.png")

print("\nAll figures written to", RES)
