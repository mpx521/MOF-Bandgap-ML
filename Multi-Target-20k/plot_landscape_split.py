"""
Three SEPARATE publication figures (font size 22, 500 dpi), reusing the saved
UMAP embedding and per-regime fingerprint:
  Fig_landscape_a_continuous.png  UMAP coloured by continuous Eg
  Fig_landscape_b_regimes.png     UMAP coloured by Eg regime
  Fig_landscape_c_fingerprint.png core descriptor fingerprint per Eg regime
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BASE = "/Users/draw/Desktop/NTU/Material-Project-ML-MOF"
OUTD = os.path.join(BASE, "Multi-Target-20k", "out_landscape")
DST  = os.path.join(BASE, "Multi-Target-20k")
emb  = pd.read_csv(os.path.join(OUTD, "embedding.csv"))
fp   = pd.read_csv(os.path.join(OUTD, "regime_fingerprint.csv"), index_col=0)

FS = 22
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans",
                     "axes.linewidth": 1.2})

bins  = [0, 1, 2, 3, 4, 100]
names = ["0–1", "1–2", "2–3", "3–4", ">4"]
emb["Eg_bin"] = pd.cut(emb["Eg"], bins=bins, labels=names, include_lowest=True)
reg_colors = ["#3b4cc0", "#7b9ff9", "#c9d7f0", "#f6b69b", "#b40426"]

# ── Figure A: continuous Eg ──────────────────────────────────────────────────
figA, axA = plt.subplots(figsize=(8.4, 7.2))
order = np.argsort(emb["Eg"].values)
scA = axA.scatter(emb["UMAP1"].values[order], emb["UMAP2"].values[order],
                  c=emb["Eg"].values[order], s=6, alpha=0.6, cmap="viridis",
                  vmin=0, vmax=5, edgecolors="none", rasterized=True)
axA.set_xlabel("UMAP-1", fontsize=FS); axA.set_ylabel("UMAP-2", fontsize=FS)
axA.set_xticks([]); axA.set_yticks([])
cb = figA.colorbar(scA, ax=axA, fraction=0.046, pad=0.02)
cb.set_label("$E_g$ (eV)", fontsize=FS); cb.ax.tick_params(labelsize=FS-2)
figA.tight_layout()
figA.savefig(os.path.join(DST, "Fig_landscape_a_continuous.png"), dpi=500, bbox_inches="tight")
figA.savefig(os.path.join(DST, "Fig_landscape_a_continuous.pdf"), bbox_inches="tight")
plt.close(figA)

# ── Figure B: discrete regimes ───────────────────────────────────────────────
figB, axB = plt.subplots(figsize=(8.4, 7.2))
for nm, col in zip(names, reg_colors):
    m = emb["Eg_bin"] == nm
    axB.scatter(emb["UMAP1"][m], emb["UMAP2"][m], s=6, alpha=0.55,
                color=col, edgecolors="none", rasterized=True, label=f"{nm} eV")
axB.set_xlabel("UMAP-1", fontsize=FS); axB.set_ylabel("UMAP-2", fontsize=FS)
axB.set_xticks([]); axB.set_yticks([])
leg = axB.legend(markerscale=3, fontsize=FS-4, loc="upper right",
                 frameon=True, title="$E_g$ regime", title_fontsize=FS-3)
figB.tight_layout()
figB.savefig(os.path.join(DST, "Fig_landscape_b_regimes.png"), dpi=500, bbox_inches="tight")
figB.savefig(os.path.join(DST, "Fig_landscape_b_regimes.pdf"), bbox_inches="tight")
plt.close(figB)

# ── Figure C: fingerprint heatmap ────────────────────────────────────────────
sel = ["pld", "lcd", "density", "volume", "net_magmom",
       "metal_EN_mean", "metal_group_mean", "metal_Cu", "metal_Co",
       "link_aromatic", "link_ring", "link_len", "link_carboxyl", "link_aromatic_N"]
nice = {"pld":"PLD","lcd":"LCD","density":"Density","volume":"Cell volume",
        "net_magmom":"Net magmom","metal_EN_mean":"Metal EN (mean)",
        "metal_group_mean":"Metal group","metal_Cu":"Cu content","metal_Co":"Co content",
        "link_aromatic":"Aromatic atoms","link_ring":"Aromatic rings",
        "link_len":"Linker length","link_carboxyl":"Carboxylate","link_aromatic_N":"Aromatic N"}
groups = (["Geometry"]*5) + (["Metal"]*4) + (["Linker"]*5)

figC, axC = plt.subplots(figsize=(9.6, 9.2))
H = fp.loc[names, sel].T.values
norm = TwoSlopeNorm(vmin=min(-1.0, H.min()), vcenter=0.0, vmax=max(1.0, H.max()))
im = axC.imshow(H, aspect="auto", cmap="RdBu_r", norm=norm)
axC.set_xticks(range(len(names)))
axC.set_xticklabels(names, fontsize=FS-2)
axC.set_xlabel("$E_g$ regime (eV)", fontsize=FS)
axC.set_yticks(range(len(sel)))
axC.set_yticklabels([nice[s] for s in sel], fontsize=FS-4)
prev = groups[0]; start = 0
for i, g in enumerate(groups + [None]):
    if g != prev:
        axC.axhline(i-0.5, color="k", lw=1.8)
        axC.text(len(names)-0.30, (start+i-1)/2, prev, rotation=90,
                 va="center", ha="left", fontsize=FS-4, fontweight="bold")
        start = i; prev = g
cb2 = figC.colorbar(im, ax=axC, fraction=0.046, pad=0.13)
cb2.set_label("standardized mean (z-score)", fontsize=FS-2); cb2.ax.tick_params(labelsize=FS-4)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        axC.text(j, i, f"{H[i,j]:.1f}", ha="center", va="center",
                 fontsize=FS-7, color="black")
figC.tight_layout()
figC.savefig(os.path.join(DST, "Fig_landscape_c_fingerprint.png"), dpi=500, bbox_inches="tight")
figC.savefig(os.path.join(DST, "Fig_landscape_c_fingerprint.pdf"), bbox_inches="tight")
plt.close(figC)

for f in ["Fig_landscape_a_continuous", "Fig_landscape_b_regimes", "Fig_landscape_c_fingerprint"]:
    print("saved", f + ".png / .pdf")
