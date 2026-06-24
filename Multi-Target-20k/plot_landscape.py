"""
Publication figure: QMOF structural landscape coloured by band gap.
Panel A: UMAP of 44 descriptors, continuous Eg colour (distribution + gradient).
Panel B: same map, discrete Eg regimes (clustering by gap).
Panel C: standardized descriptor fingerprint per Eg regime (core features).
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm

BASE = "/Users/draw/Desktop/NTU/Material-Project-ML-MOF"
OUTD = os.path.join(BASE, "Multi-Target-20k", "out_landscape")
emb  = pd.read_csv(os.path.join(OUTD, "embedding.csv"))
fp   = pd.read_csv(os.path.join(OUTD, "regime_fingerprint.csv"), index_col=0)

FS = 20
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans",
                     "axes.linewidth": 1.2})

# regimes
bins  = [0, 1, 2, 3, 4, 100]
names = ["0–1", "1–2", "2–3", "3–4", ">4"]
emb["Eg_bin"] = pd.cut(emb["Eg"], bins=bins, labels=names, include_lowest=True)
reg_colors = ["#3b4cc0", "#7b9ff9", "#c9d7f0", "#f6b69b", "#b40426"]  # cool->warm

# curated, interpretable descriptors for the fingerprint (grouped)
sel = [
    # geometry
    "pld", "lcd", "density", "volume", "net_magmom",
    # metal
    "metal_EN_mean", "metal_group_mean", "metal_Cu", "metal_Co",
    # linker
    "link_aromatic", "link_ring", "link_len", "link_carboxyl", "link_aromatic_N",
]
nice = {"pld":"PLD","lcd":"LCD","density":"Density","volume":"Cell volume",
        "net_magmom":"Net magmom","metal_EN_mean":"Metal EN (mean)",
        "metal_group_mean":"Metal group","metal_Cu":"Cu content","metal_Co":"Co content",
        "link_aromatic":"Aromatic atoms","link_ring":"Aromatic rings",
        "link_len":"Linker length","link_carboxyl":"Carboxylate","link_aromatic_N":"Aromatic N"}
groups = (["Geometry"]*5) + (["Metal"]*4) + (["Linker"]*5)

fig = plt.figure(figsize=(20, 8.5))
gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.28)

# ── Panel A: continuous Eg ───────────────────────────────────────────────────
axA = fig.add_subplot(gs[0, 0])
order = np.argsort(emb["Eg"].values)   # plot low gap first so high-gap on top
scA = axA.scatter(emb["UMAP1"].values[order], emb["UMAP2"].values[order],
                  c=emb["Eg"].values[order], s=5, alpha=0.6, cmap="viridis",
                  vmin=0, vmax=5, edgecolors="none", rasterized=True)
axA.set_title("(a) Structural landscape\ncoloured by band gap", fontsize=FS)
axA.set_xlabel("UMAP-1", fontsize=FS); axA.set_ylabel("UMAP-2", fontsize=FS)
axA.set_xticks([]); axA.set_yticks([])
cb = fig.colorbar(scA, ax=axA, fraction=0.046, pad=0.02)
cb.set_label("$E_g$ (eV)", fontsize=FS-2); cb.ax.tick_params(labelsize=FS-4)

# ── Panel B: discrete regimes ────────────────────────────────────────────────
axB = fig.add_subplot(gs[0, 1])
for nm, col in zip(names, reg_colors):
    m = emb["Eg_bin"] == nm
    axB.scatter(emb["UMAP1"][m], emb["UMAP2"][m], s=5, alpha=0.55,
                color=col, edgecolors="none", rasterized=True, label=f"{nm} eV")
axB.set_title("(b) Band-gap regimes\nin structural space", fontsize=FS)
axB.set_xlabel("UMAP-1", fontsize=FS); axB.set_ylabel("")
axB.set_xticks([]); axB.set_yticks([])
leg = axB.legend(markerscale=3, fontsize=FS-6, loc="upper right",
                 frameon=True, title="$E_g$", title_fontsize=FS-5)

# ── Panel C: fingerprint heatmap ─────────────────────────────────────────────
axC = fig.add_subplot(gs[0, 2])
H = fp.loc[names, sel].T.values   # rows=descriptors, cols=regimes
norm = TwoSlopeNorm(vmin=min(-1.0, H.min()), vcenter=0.0, vmax=max(1.0, H.max()))
im = axC.imshow(H, aspect="auto", cmap="RdBu_r", norm=norm)
axC.set_xticks(range(len(names)))
axC.set_xticklabels([f"{n}" for n in names], fontsize=FS-4)
axC.set_xlabel("$E_g$ regime (eV)", fontsize=FS)
axC.set_yticks(range(len(sel)))
axC.set_yticklabels([nice[s] for s in sel], fontsize=FS-6)
axC.set_title("(c) Core feature fingerprint\nper band-gap regime", fontsize=FS)
# group separators + labels
prev = groups[0]; start = 0
for i, g in enumerate(groups + [None]):
    if g != prev:
        axC.axhline(i-0.5, color="k", lw=1.5)
        axC.text(len(names)-0.35, (start+i-1)/2, prev, rotation=90,
                 va="center", ha="left", fontsize=FS-6, fontweight="bold")
        start = i; prev = g
cb2 = fig.colorbar(im, ax=axC, fraction=0.046, pad=0.12)
cb2.set_label("standardized mean (z-score)", fontsize=FS-4); cb2.ax.tick_params(labelsize=FS-5)
# annotate values
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        axC.text(j, i, f"{H[i,j]:.1f}", ha="center", va="center",
                 fontsize=FS-9, color="black")

fig.suptitle("Structure–band-gap landscape of the QMOF database (20,360 MOFs)",
             fontsize=FS+2, y=1.02)
out = os.path.join(BASE, "Multi-Target-20k", "Fig_QMOF_landscape_bandgap.png")
fig.savefig(out, dpi=500, bbox_inches="tight")
fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
print("saved", out)
print("saved", out.replace(".png", ".pdf"))
