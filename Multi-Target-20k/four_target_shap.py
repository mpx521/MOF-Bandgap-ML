"""
QMOF multi-target ML (full 20k) — band gap (Eg) and pore-limiting diameter (PLD)
=================================================================================
Trains one interpretable XGBoost model per target on the full QMOF database
using named physico-chemical descriptors, with 5-fold cross-validation and
SHAP attribution.

Reads  : qmof_database/qmof.csv
Writes : out/features.csv            full design matrix + both targets
         out/feature_groups.json     feature -> {geometry|metal|linker}
         out/<target>_cv_metrics.json
         out/<target>_cv_predictions.csv
         out/<target>_xgb_model.json
         out/<target>_shap_bar.png        feature importance (top 20)
         out/<target>_shap_beeswarm.png   SHAP beeswarm (top 20)
         out/<target>_group_contrib.png   geometry/metal/linker contribution
         out/<target>_parity.png          CV predicted vs true

Targets
  Eg  = outputs.pbe.bandgap   (eV)
  PLD = info.pld              (Å, pore-limiting diameter; Zeo++)
Note: PLD is excluded from the feature set when PLD is the target, and the band
gap is never a feature (targets are predicted from composition+geometry only).
"""

import os, ast, re, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error
import shap

BASE = os.path.dirname(os.path.abspath(__file__))
QMOF = os.path.join(BASE, "qmof_database", "qmof.csv")
ZEOPP = os.path.join(BASE, "out", "zeopp_results.csv")
OUT  = os.path.join(BASE, "out4")
os.makedirs(OUT, exist_ok=True)
DPI, FS = 500, 22
FS_CB, FS_CB_TK, FS_ANN = 22, 20, 18

# ─── Element reference data ──────────────────────────────────────────────────
EN = {"Li":0.98,"Be":1.57,"Na":0.93,"Mg":1.31,"Al":1.61,"K":0.82,"Ca":1.00,
 "Sc":1.36,"Ti":1.54,"V":1.63,"Cr":1.66,"Mn":1.55,"Fe":1.83,"Co":1.88,
 "Ni":1.91,"Cu":1.90,"Zn":1.65,"Ga":1.81,"Rb":0.82,"Sr":0.95,"Y":1.22,
 "Zr":1.33,"Nb":1.60,"Mo":2.16,"Ru":2.20,"Rh":2.28,"Pd":2.20,"Ag":1.93,
 "Cd":1.69,"In":1.78,"Sn":1.96,"Cs":0.79,"Ba":0.89,"La":1.10,"Ce":1.12,
 "Pr":1.13,"Nd":1.14,"Sm":1.17,"Eu":1.20,"Gd":1.20,"Tb":1.10,"Dy":1.22,
 "Ho":1.23,"Er":1.24,"Tm":1.25,"Yb":1.10,"Lu":1.27,"Hf":1.30,"Ta":1.50,
 "W":2.36,"Re":1.90,"Os":2.20,"Ir":2.20,"Pt":2.28,"Au":2.54,"Hg":2.00,
 "Pb":2.33,"Bi":2.02,"Th":1.30,"U":1.38}
PERIOD = {"Li":2,"Be":2,"Na":3,"Mg":3,"Al":3,"K":4,"Ca":4,"Sc":4,"Ti":4,"V":4,
 "Cr":4,"Mn":4,"Fe":4,"Co":4,"Ni":4,"Cu":4,"Zn":4,"Ga":4,"Rb":5,"Sr":5,"Y":5,
 "Zr":5,"Nb":5,"Mo":5,"Ru":5,"Rh":5,"Pd":5,"Ag":5,"Cd":5,"In":5,"Sn":5,"Cs":6,
 "Ba":6,"La":6,"Ce":6,"Pr":6,"Nd":6,"Sm":6,"Eu":6,"Gd":6,"Tb":6,"Dy":6,"Ho":6,
 "Er":6,"Tm":6,"Yb":6,"Lu":6,"Hf":6,"Ta":6,"W":6,"Re":6,"Os":6,"Ir":6,"Pt":6,
 "Au":6,"Hg":6,"Pb":6,"Bi":6,"Th":7,"U":7}
GROUP = {"Li":1,"Be":2,"Na":1,"Mg":2,"Al":13,"K":1,"Ca":2,"Sc":3,"Ti":4,"V":5,
 "Cr":6,"Mn":7,"Fe":8,"Co":9,"Ni":10,"Cu":11,"Zn":12,"Ga":13,"Rb":1,"Sr":2,
 "Y":3,"Zr":4,"Nb":5,"Mo":6,"Ru":8,"Rh":9,"Pd":10,"Ag":11,"Cd":12,"In":13,
 "Sn":14,"Cs":1,"Ba":2,"La":3,"Ce":3,"Pr":3,"Nd":3,"Sm":3,"Eu":3,"Gd":3,
 "Tb":3,"Dy":3,"Ho":3,"Er":3,"Tm":3,"Yb":3,"Lu":3,"Hf":4,"Ta":5,"W":6,"Re":7,
 "Os":8,"Ir":9,"Pt":10,"Au":11,"Hg":12,"Pb":14,"Bi":15,"Th":3,"U":3}
METALS = set(EN.keys())

def parse_list(s):
    try:
        v = ast.literal_eval(s); return v if isinstance(v, list) else []
    except Exception:
        return []

def metal_elements(node_strs):
    out = []
    for t in node_strs:
        for el in re.findall(r"\[([A-Z][a-z]?)", t):
            if el in METALS: out.append(el)
    return out

def linker_features(linker_strs):
    j = " . ".join(linker_strs)
    return dict(
        link_len=len(j), link_count=len(linker_strs),
        link_aromatic=sum(j.count(c) for c in "cnos"),
        link_ring=len(re.findall(r"\d", j)),
        link_carboxyl=j.count("C(=O)[O-]")+j.count("[O-]C(=O)")+j.count("[O-]C=O"),
        link_N=j.count("n")+j.count("N"), link_O=j.count("o")+j.count("O"),
        link_S=j.count("s")+j.count("S"),
        link_halogen=sum(j.count(x) for x in ["F","Cl","Br","I"]),
        link_double=j.count("="), link_aromatic_N=j.count("n"))

# ─── Load & build feature table ──────────────────────────────────────────────
print("Reading qmof.csv …")
df = pd.read_csv(QMOF, low_memory=False)
df["Eg"]  = pd.to_numeric(df["outputs.pbe.bandgap"], errors="coerce")
df["PLD"] = pd.to_numeric(df["info.pld"], errors="coerce")

# merge Zeo++ void fraction + surface area
print("Merging Zeo++ results …")
zp = pd.read_csv(ZEOPP)
zp["VF"] = pd.to_numeric(zp["void_fraction"], errors="coerce")
zp["SA"] = pd.to_numeric(zp["asa_m2_g"], errors="coerce")
df = df.merge(zp[["qmof_id","VF","SA"]], on="qmof_id", how="left")

df = df.dropna(subset=["Eg", "PLD", "VF", "SA"]).reset_index(drop=True)
print(f"  {len(df)} MOFs with Eg, PLD, VF, SA")

GEO = {"natoms":"info.natoms","pld":"info.pld","lcd":"info.lcd",
       "density":"info.density","volume":"info.volume",
       "spacegroup":"info.symmetry.spacegroup_number",
       "net_magmom":"outputs.pbe.net_magmom"}
for c in GEO.values(): df[c] = pd.to_numeric(df[c], errors="coerce")

node_lists  = df["info.mofid.smiles_nodes"].apply(parse_list)
metal_lists = node_lists.apply(metal_elements)
link_lists  = df["info.mofid.smiles_linkers"].apply(parse_list)
from collections import Counter
freq = Counter(m for lst in metal_lists for m in lst)
TOP_METALS = [m for m,_ in freq.most_common(20)]
print(f"  top metals: {TOP_METALS}")

rows = []
for i in range(len(df)):
    r = {k: df.at[i, c] for k, c in GEO.items()}
    ml = metal_lists.iloc[i]
    for m in TOP_METALS: r[f"metal_{m}"] = ml.count(m)
    r["n_metal_atoms"] = len(ml); r["n_metal_types"] = len(set(ml))
    ens=[EN[m] for m in ml if m in EN]; pds=[PERIOD[m] for m in ml if m in PERIOD]
    gps=[GROUP[m] for m in ml if m in GROUP]
    r["metal_EN_mean"]=np.mean(ens) if ens else 0.0
    r["metal_EN_max"]=np.max(ens) if ens else 0.0
    r["metal_period_mean"]=np.mean(pds) if pds else 0.0
    r["metal_group_mean"]=np.mean(gps) if gps else 0.0
    r.update(linker_features(link_lists.iloc[i]))
    rows.append(r)

feat = pd.DataFrame(rows)
feat = feat.fillna(feat.median(numeric_only=True))
feat["Eg"] = df["Eg"].values; feat["PLD"] = df["PLD"].values
feat["VF"] = df["VF"].values; feat["SA"] = df["SA"].values
feat["qmof_id"] = df["qmof_id"].values

groups = {}
for k in GEO: groups[k] = "geometry"
for m in TOP_METALS: groups[f"metal_{m}"] = "metal"
for k in ["n_metal_atoms","n_metal_types","metal_EN_mean","metal_EN_max",
          "metal_period_mean","metal_group_mean"]: groups[k] = "metal"
for k in feat.columns:
    if k.startswith("link_"): groups[k] = "linker"

feat.to_csv(os.path.join(OUT, "features.csv"), index=False)
with open(os.path.join(OUT, "feature_groups.json"), "w") as f:
    json.dump({"groups":groups, "top_metals":TOP_METALS}, f, indent=2)

# ─── Style helpers ───────────────────────────────────────────────────────────
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":FS,
    "axes.facecolor":"white","figure.facecolor":"white",
    "xtick.labelsize":FS,"ytick.labelsize":FS,"axes.linewidth":1.1})
GROUP_COLOR = {"geometry":"#4C72B0","metal":"#DD8452","linker":"#55A868"}
PRETTY = {"natoms":"N atoms","pld":"PLD","lcd":"LCD","density":"Density",
 "volume":"Cell volume","spacegroup":"Space group #","net_magmom":"Net magmom",
 "n_metal_atoms":"N metal atoms","n_metal_types":"N metal types",
 "metal_EN_mean":"Metal EN (mean)","metal_EN_max":"Metal EN (max)",
 "metal_period_mean":"Metal period","metal_group_mean":"Metal group",
 "link_len":"Linker length","link_count":"N linkers","link_aromatic":"Aromatic atoms",
 "link_ring":"Ring closures","link_carboxyl":"Carboxylate groups","link_N":"Linker N",
 "link_O":"Linker O","link_S":"Linker S","link_halogen":"Linker halogen",
 "link_double":"Double bonds","link_aromatic_N":"Aromatic N"}
def lab(f):
    if f.startswith("metal_") and f[6:] in TOP_METALS: return f[6:]
    return PRETTY.get(f, f)
def frame(ax, grid="x"):
    ax.set_facecolor("white")
    for s in ("top","right","left","bottom"):
        ax.spines[s].set_visible(True); ax.spines[s].set_edgecolor("#333333"); ax.spines[s].set_linewidth(1.1)
    if grid: ax.grid(True, axis=grid, color="#E6E6E6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FS, direction="out", width=1.1, length=5, colors="#333333", top=False, right=False)
def savefig(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("  saved", name)

PARAMS = dict(n_estimators=600, max_depth=6, learning_rate=0.03,
              subsample=0.8, colsample_bytree=0.8, random_state=42,
              tree_method="hist", verbosity=0)

TARGETS = {
    "Eg":  dict(unit="eV",     title="Band gap E$_g$",        xlabel="DFT band gap [eV]"),
    "PLD": dict(unit="Å",      title="Pore-limiting diameter", xlabel="Zeo++ PLD [Å]"),
    "VF":  dict(unit="",       title="Void fraction",          xlabel="Zeo++ void fraction"),
    "SA":  dict(unit="m²/g",   title="Surface area",           xlabel="Zeo++ ASA [m²/g]"),
}

# the four targets are never features; for the three pore-geometry targets we
# additionally exclude the raw pore-geometry block so they are predicted from
# chemistry (metal+linker) + cell size, not from a near-tautological geometry
# duplicate (e.g. density ≈ 1 − void fraction).
PORE_BLOCK = {"pld", "lcd", "density", "volume"}

# ─── Per-target training + SHAP ──────────────────────────────────────────────
summary = {}
for tgt, cfg in TARGETS.items():
    print(f"\n=== Target: {tgt} ({cfg['unit'] or '–'}) ===")
    drop = {"Eg","PLD","VF","SA","qmof_id"}
    if tgt in ("PLD", "VF", "SA"):
        drop |= PORE_BLOCK            # predict porosity from chemistry, not geometry
    FEATURES = [c for c in feat.columns if c not in drop]
    X = feat[FEATURES].astype(float)
    y = feat[tgt].astype(float).values
    U  = cfg["unit"]
    UB = f"[{U}]" if U else ""          # bracketed unit, empty for unitless VF
    US = f" {U}" if U else ""           # suffixed unit with leading space

    model = XGBRegressor(**PARAMS)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_cv = cross_val_predict(model, X.values, y, cv=kf)
    met = dict(target=tgt, unit=cfg["unit"],
               cv_r2=float(r2_score(y, y_cv)),
               cv_mae=float(mean_absolute_error(y, y_cv)),
               cv_rmse=float(np.sqrt(((y-y_cv)**2).mean())),
               n=int(len(y)), n_features=len(FEATURES))
    summary[tgt] = met
    print(f"  CV-5  R2={met['cv_r2']:.3f}  MAE={met['cv_mae']:.3f}{US}  "
          f"RMSE={met['cv_rmse']:.3f}{US}")

    model.fit(X.values, y)
    model.save_model(os.path.join(OUT, f"{tgt}_xgb_model.json"))
    with open(os.path.join(OUT, f"{tgt}_cv_metrics.json"), "w") as f:
        json.dump(met, f, indent=2)
    pd.DataFrame({"y_true":y, "y_pred_cv":y_cv}).to_csv(
        os.path.join(OUT, f"{tgt}_cv_predictions.csv"), index=False)

    # SHAP
    print("  computing SHAP …")
    sv = shap.TreeExplainer(model).shap_values(X)
    ma = np.abs(sv).mean(axis=0); order = np.argsort(ma)[::-1]
    fcolor = [GROUP_COLOR[groups[FEATURES[i]]] for i in range(len(FEATURES))]

    # parity
    lim = [min(y.min(), y_cv.min()), max(y.max(), y_cv.max())]
    pad = 0.04*(lim[1]-lim[0]); lim=[lim[0]-pad, lim[1]+pad]
    fig, ax = plt.subplots(figsize=(7.5,7)); frame(ax, grid=None)
    ax.plot(lim, lim, "--", color="#999999", lw=1.4)
    ax.scatter(y, y_cv, c="#55A868", s=20, alpha=0.35, edgecolors="white", linewidths=0.2, rasterized=True)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(cfg["xlabel"], fontsize=FS); ax.set_ylabel(f"ML predicted {UB}".strip(), fontsize=FS)
    ax.set_title(f"{cfg['title']} — 5-fold CV", fontsize=FS)
    ax.text(0.05,0.95, f"$R^2$ = {met['cv_r2']:.3f}\nMAE = {met['cv_mae']:.3f}{US}\n"
            f"RMSE = {met['cv_rmse']:.3f}{US}\n$n$ = {met['n']:,}",
            transform=ax.transAxes, fontsize=FS-2, va="top", ha="left", linespacing=1.5)
    savefig(fig, f"{tgt}_parity.png")

    # importance bar (top 20)
    TOPN=20; top=order[:TOPN][::-1]
    fig, ax = plt.subplots(figsize=(10,10))
    ax.barh([lab(FEATURES[i]) for i in top], ma[top],
            color=[fcolor[i] for i in top], edgecolor="white", height=0.7)
    for i,v in zip(top, ma[top]):
        ax.text(v+ma.max()*0.01, list(top).index(i), f"{v:.3f}", va="center", fontsize=FS_ANN, color="#222")
    ax.set_xlabel(f"mean(|SHAP|) {UB}".strip(), fontsize=FS)
    ax.set_title(f"Feature importance — {cfg['title']}", fontsize=FS)
    ax.set_xlim(0, ma.max()*1.18); frame(ax,"x")
    h=[plt.Rectangle((0,0),1,1,color=c) for c in GROUP_COLOR.values()]
    ax.legend(h,[g.capitalize() for g in GROUP_COLOR], fontsize=FS_ANN, loc="lower right")
    savefig(fig, f"{tgt}_shap_bar.png")

    # beeswarm
    fig, ax = plt.subplots(figsize=(11,10)); np.random.seed(42)
    oa = order[:TOPN][::-1]
    for yi, fi in enumerate(oa):
        s=sv[:,fi]; fv=X.iloc[:,fi].values; fn=(fv-fv.min())/(np.ptp(fv)+1e-9)
        j=np.random.uniform(-0.28,0.28,size=len(s))
        ax.scatter(s, yi+j, c=fn, cmap="RdBu_r", vmin=0, vmax=1, s=8, alpha=0.45, linewidths=0, rasterized=True)
    ax.set_yticks(range(TOPN)); ax.set_yticklabels([lab(FEATURES[i]) for i in oa], fontsize=FS)
    ax.axvline(0, color="#888", lw=1.0, ls="--")
    ax.set_xlabel(f"SHAP value {UB}".strip(), fontsize=FS)
    ax.set_title(f"SHAP beeswarm — {cfg['title']}", fontsize=FS); frame(ax,"x")
    cb=plt.colorbar(plt.cm.ScalarMappable(cmap="RdBu_r", norm=Normalize(0,1)), ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Feature value (low → high)", fontsize=FS_CB); cb.ax.tick_params(labelsize=FS_CB_TK)
    savefig(fig, f"{tgt}_shap_beeswarm.png")

    # group contribution
    gt={}
    for gn in GROUP_COLOR:
        idx=[i for i in range(len(FEATURES)) if groups[FEATURES[i]]==gn]
        gt[gn]=float(np.abs(sv[:,idx]).sum(axis=1).mean())
    tot=sum(gt.values())
    fig, ax = plt.subplots(figsize=(8.5,7))
    gn=list(gt); vals=[gt[g] for g in gn]
    bars=ax.bar([g.capitalize() for g in gn], vals, color=[GROUP_COLOR[g] for g in gn], edgecolor="white", width=0.65)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2, v+max(vals)*0.01, f"{v:.3f}\n({100*v/tot:.0f}%)", ha="center", va="bottom", fontsize=FS_ANN)
    ax.set_ylabel(f"mean total |SHAP| {UB}".strip(), fontsize=FS)
    ax.set_title(f"Contribution by block — {cfg['title']}", fontsize=FS)
    ax.set_ylim(0, max(vals)*1.2); frame(ax,"y")
    savefig(fig, f"{tgt}_group_contrib.png")
    met["group_contrib"]=gt
    print("  top-8:", [(lab(FEATURES[i]), round(ma[i],4)) for i in order[:8]])

with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\nAll done →", OUT)
for t,m in summary.items():
    u = f" {m['unit']}" if m['unit'] else ""
    print(f"  {t:4s}  R2={m['cv_r2']:.3f}  MAE={m['cv_mae']:.3f}{u}  (n={m['n']:,})")
