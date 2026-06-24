"""
QMOF band-gap — Step 5 : SHAP & contribution figures (publication quality)
==========================================================================
Uses the interpretable XGBoost model (step 4) to produce six separate figures,
each its own file, 22-pt fonts, 500 DPI:

  fig_shap_bar.png        global feature importance  = mean|SHAP|, top 20
  fig_shap_beeswarm.png   SHAP beeswarm, top 20 features
  fig_group_contrib.png   total SHAP contribution by block: geometry/metal/linker
  fig_metal_contrib.png   per-metal mean|SHAP| (which metals drive the gap)
  fig_linker_contrib.png  per-linker-descriptor mean|SHAP|
  fig_shap_dependence.png SHAP dependence for the single most important feature

Reads : interpret/features.csv , xgb_model.json , feature_groups.json
"""

import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from xgboost import XGBRegressor
import shap

BASE = os.path.dirname(os.path.abspath(__file__))
INT  = os.path.join(BASE, "interpret")
DPI       = 500
FS        = 22   # base font (axes labels, titles, ticks)
FS_CB     = 22   # colorbar label
FS_CB_TK  = 20   # colorbar tick labels
FS_ANN    = 18   # inline value annotations (kept slightly smaller to avoid overlap)

plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":FS,
    "axes.facecolor":"white", "figure.facecolor":"white",
    "xtick.labelsize":FS, "ytick.labelsize":FS,
    "axes.linewidth":1.1, "svg.fonttype":"none",
})
TX = "#222222"

# refined, muted "high-end journal" palette
GROUP_COLOR = {"geometry":"#4C72B0", "metal":"#DD8452", "linker":"#55A868"}

def frame(ax, grid="x"):
    """Journal frame: full four-side border, faint grid on one axis."""
    ax.set_facecolor("white")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_edgecolor("#333333"); ax.spines[s].set_linewidth(1.1)
    if grid:
        ax.grid(True, axis=grid, color="#E6E6E6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FS, direction="out", width=1.1, length=5,
                   colors="#333333", top=False, right=False)

# pretty labels
PRETTY = {
    "natoms":"N atoms","pld":"PLD","lcd":"LCD","density":"Density",
    "volume":"Cell volume","spacegroup":"Space group #","net_magmom":"Net magmom",
    "n_metal_atoms":"N metal atoms","n_metal_types":"N metal types",
    "metal_EN_mean":"Metal EN (mean)","metal_EN_max":"Metal EN (max)",
    "metal_period_mean":"Metal period","metal_group_mean":"Metal group",
    "link_len":"Linker length","link_count":"N linkers","link_aromatic":"Aromatic atoms",
    "link_ring":"Ring closures","link_carboxyl":"Carboxylate groups","link_N":"Linker N",
    "link_O":"Linker O","link_S":"Linker S","link_halogen":"Linker halogen",
    "link_double":"Double bonds","link_aromatic_N":"Aromatic N",
}
def lab(f):
    if f.startswith("metal_") and f[6:] in (
        "Zn Cu Cd Ag Zr Al Co Mn Ni K Na Fe Tb Gd Hf Ca Mo Nd Sm Dy".split()):
        return f[6:]                     # bare element symbol
    return PRETTY.get(f, f)

def save(fig, name):
    fig.tight_layout()
    out = os.path.join(INT, name)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Saved:", out)

# ─── Load model + data ───────────────────────────────────────────────────────
with open(os.path.join(INT, "feature_groups.json")) as f:
    meta = json.load(f)
FEATURES = meta["features"]; GROUPS = meta["groups"]
feat = pd.read_csv(os.path.join(INT, "features.csv"))
X = feat[FEATURES].astype(float)
model = XGBRegressor(); model.load_model(os.path.join(INT, "xgb_model.json"))

print("Computing SHAP values …")
expl = shap.TreeExplainer(model)
sv   = expl.shap_values(X)                       # (n, n_features)
mean_abs = np.abs(sv).mean(axis=0)
order = np.argsort(mean_abs)[::-1]

fcolor = [GROUP_COLOR[GROUPS[FEATURES[i]]] for i in range(len(FEATURES))]

# ═══ fig 1 : global importance bar (top 20) ═══════════════════════════════════
TOPN = 20
top = order[:TOPN][::-1]
fig, ax = plt.subplots(figsize=(10, 10))
ax.barh([lab(FEATURES[i]) for i in top], mean_abs[top],
        color=[fcolor[i] for i in top], edgecolor="white", height=0.7)
for i, v in zip(top, mean_abs[top]):
    ax.text(v + mean_abs.max()*0.01, list(top).index(i), f"{v:.3f}",
            va="center", fontsize=FS_ANN, color=TX)
ax.set_xlabel("mean(|SHAP|) [eV]", fontsize=FS)
ax.set_title("Feature importance — QMOF band gap", fontsize=FS)
ax.set_xlim(0, mean_abs.max()*1.18)
frame(ax, "x")
handles = [plt.Rectangle((0,0),1,1,color=c) for c in GROUP_COLOR.values()]
ax.legend(handles, [g.capitalize() for g in GROUP_COLOR],
          fontsize=FS_ANN, loc="lower right", framealpha=0.95, edgecolor="#CCC")
save(fig, "fig_shap_bar.png")

# ═══ fig 2 : beeswarm (top 20) ════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(11, 10))
np.random.seed(42)
order_asc = order[:TOPN][::-1]
for yi, fi in enumerate(order_asc):
    s = sv[:, fi]; fv = X.iloc[:, fi].values
    fn = (fv - fv.min())/(np.ptp(fv)+1e-9)
    j = np.random.uniform(-0.28, 0.28, size=len(s))
    ax.scatter(s, yi+j, c=fn, cmap="RdBu_r", vmin=0, vmax=1,
               s=10, alpha=0.5, linewidths=0, rasterized=True)
ax.set_yticks(range(TOPN)); ax.set_yticklabels([lab(FEATURES[i]) for i in order_asc], fontsize=FS)
ax.axvline(0, color="#888", lw=1.0, ls="--")
ax.set_xlabel("SHAP value [eV]", fontsize=FS)
ax.set_title("SHAP beeswarm — QMOF band gap", fontsize=FS)
frame(ax, "x")
cb = plt.colorbar(plt.cm.ScalarMappable(cmap="RdBu_r", norm=Normalize(0,1)),
                  ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Feature value (low → high)", fontsize=FS_CB); cb.ax.tick_params(labelsize=FS_CB_TK)
save(fig, "fig_shap_beeswarm.png")

# ═══ fig 3 : group contribution (geometry / metal / linker) ═══════════════════
group_tot = {}
for gname in GROUP_COLOR:
    idx = [i for i in range(len(FEATURES)) if GROUPS[FEATURES[i]] == gname]
    group_tot[gname] = np.abs(sv[:, idx]).sum(axis=1).mean()
tot = sum(group_tot.values())
fig, ax = plt.subplots(figsize=(8.5, 7))
gnames = list(group_tot.keys())
vals   = [group_tot[g] for g in gnames]
bars = ax.bar([g.capitalize() for g in gnames], vals,
              color=[GROUP_COLOR[g] for g in gnames], edgecolor="white", width=0.65)
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v+max(vals)*0.01,
            f"{v:.3f}\n({100*v/tot:.0f}%)", ha="center", va="bottom", fontsize=FS_ANN)
ax.set_ylabel("mean total |SHAP| [eV]", fontsize=FS)
ax.set_title("Contribution by descriptor block", fontsize=FS)
ax.set_ylim(0, max(vals)*1.2)
frame(ax, "y")
save(fig, "fig_group_contrib.png")

# ═══ fig 4 : per-metal contribution ═══════════════════════════════════════════
metal_feats = [f for f in FEATURES if f.startswith("metal_")
               and f[6:] in "Zn Cu Cd Ag Zr Al Co Mn Ni K Na Fe Tb Gd Hf Ca Mo Nd Sm Dy".split()]
mi = [(f[6:], mean_abs[FEATURES.index(f)]) for f in metal_feats]
mi.sort(key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(9, 9))
ax.barh([m for m,_ in mi], [v for _,v in mi],
        color=GROUP_COLOR["metal"], edgecolor="white", height=0.7)
ax.set_xlabel("mean(|SHAP|) [eV]", fontsize=FS)
ax.set_title("Metal-node contribution to band gap", fontsize=FS)
frame(ax, "x")
save(fig, "fig_metal_contrib.png")

# ═══ fig 5 : per-linker-descriptor contribution ══════════════════════════════
link_feats = [f for f in FEATURES if f.startswith("link_")]
li = [(lab(f), mean_abs[FEATURES.index(f)]) for f in link_feats]
li.sort(key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(9.5, 8))
ax.barh([m for m,_ in li], [v for _,v in li],
        color=GROUP_COLOR["linker"], edgecolor="white", height=0.7)
ax.set_xlabel("mean(|SHAP|) [eV]", fontsize=FS)
ax.set_title("Linker contribution to band gap", fontsize=FS)
frame(ax, "x")
save(fig, "fig_linker_contrib.png")

# ═══ fig 6 : SHAP dependence for the #1 feature ═══════════════════════════════
fi = order[0]
fv = X.iloc[:, fi].values; s = sv[:, fi]
# colour by the most-correlated other feature
corr = [abs(np.corrcoef(fv, X.iloc[:, j].values)[0,1]) if j != fi else 0
        for j in range(len(FEATURES))]
cj = int(np.argmax(corr)); cvv = X.iloc[:, cj].values
cn = (cvv - cvv.min())/(np.ptp(cvv)+1e-9)
fig, ax = plt.subplots(figsize=(8.5, 7))
sc = ax.scatter(fv, s, c=cn, cmap="RdYlBu_r", vmin=0, vmax=1,
                s=14, alpha=0.55, edgecolors="none", rasterized=True)
ax.axhline(0, color="#AAA", lw=1.0, ls=":")
ax.set_xlabel(lab(FEATURES[fi]), fontsize=FS)
ax.set_ylabel("SHAP value [eV]", fontsize=FS)
ax.set_title(f"SHAP dependence: {lab(FEATURES[fi])}", fontsize=FS)
frame(ax, None)
cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
cb.set_label(lab(FEATURES[cj]), fontsize=FS_CB); cb.ax.tick_params(labelsize=FS_CB_TK)
save(fig, "fig_shap_dependence.png")

# ─── summary ─────────────────────────────────────────────────────────────────
print("\nTop-10 features by mean|SHAP|:")
for r, i in enumerate(order[:10], 1):
    print(f"  {r:2d}. {lab(FEATURES[i]):20s} [{GROUPS[FEATURES[i]]:8s}] {mean_abs[i]:.4f} eV")
print("\nBlock contribution:", {k: round(v,4) for k,v in group_tot.items()})
