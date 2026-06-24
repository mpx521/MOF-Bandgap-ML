"""
QMOF band-gap — Step 4 : interpretable descriptors + XGBoost
============================================================
The GNN (steps 1-3) is an accurate but black-box model. For SHAP / feature-
importance / metal- & linker-contribution analysis we need a *tabular* model
with named physical descriptors. This script builds that feature table from the
QMOF metadata and trains an XGBoost band-gap regressor.

Reads  : qmof_database/qmof.csv
Writes : interpret/features.csv     full design matrix + band gap
         interpret/xgb_model.json   trained model
         interpret/cv_metrics.json  5-fold CV R²/MAE/RMSE
         interpret/feature_groups.json  mapping feature -> {geometry|metal|linker}

Feature blocks
  geometry : natoms, pld, lcd, density, volume, spacegroup#, net_magmom
  metal    : per-metal count features (one column per common metal element),
             plus n_metal_types, mean electronegativity / period / group of the
             metal nodes
  linker   : counts parsed from linker SMILES — aromatic rings, N/O/S/halogen
             donor atoms, carboxylate groups, conjugation length, linker length
"""

import os, ast, re, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error

BASE = os.path.dirname(os.path.abspath(__file__))
QMOF = os.path.join(BASE, "qmof_database", "qmof.csv")
OUT  = os.path.join(BASE, "interpret")
os.makedirs(OUT, exist_ok=True)

# ─── Element reference data (Pauling EN, period, group) ──────────────────────
EN = {  # Pauling electronegativity
    "Li":0.98,"Be":1.57,"Na":0.93,"Mg":1.31,"Al":1.61,"K":0.82,"Ca":1.00,
    "Sc":1.36,"Ti":1.54,"V":1.63,"Cr":1.66,"Mn":1.55,"Fe":1.83,"Co":1.88,
    "Ni":1.91,"Cu":1.90,"Zn":1.65,"Ga":1.81,"Rb":0.82,"Sr":0.95,"Y":1.22,
    "Zr":1.33,"Nb":1.60,"Mo":2.16,"Ru":2.20,"Rh":2.28,"Pd":2.20,"Ag":1.93,
    "Cd":1.69,"In":1.78,"Sn":1.96,"Cs":0.79,"Ba":0.89,"La":1.10,"Ce":1.12,
    "Pr":1.13,"Nd":1.14,"Sm":1.17,"Eu":1.20,"Gd":1.20,"Tb":1.10,"Dy":1.22,
    "Ho":1.23,"Er":1.24,"Tm":1.25,"Yb":1.10,"Lu":1.27,"Hf":1.30,"Ta":1.50,
    "W":2.36,"Re":1.90,"Os":2.20,"Ir":2.20,"Pt":2.28,"Au":2.54,"Hg":2.00,
    "Pb":2.33,"Bi":2.02,"Th":1.30,"U":1.38,
}
PERIOD = {  # row in periodic table
    "Li":2,"Be":2,"Na":3,"Mg":3,"Al":3,"K":4,"Ca":4,"Sc":4,"Ti":4,"V":4,
    "Cr":4,"Mn":4,"Fe":4,"Co":4,"Ni":4,"Cu":4,"Zn":4,"Ga":4,"Rb":5,"Sr":5,
    "Y":5,"Zr":5,"Nb":5,"Mo":5,"Ru":5,"Rh":5,"Pd":5,"Ag":5,"Cd":5,"In":5,
    "Sn":5,"Cs":6,"Ba":6,"La":6,"Ce":6,"Pr":6,"Nd":6,"Sm":6,"Eu":6,"Gd":6,
    "Tb":6,"Dy":6,"Ho":6,"Er":6,"Tm":6,"Yb":6,"Lu":6,"Hf":6,"Ta":6,"W":6,
    "Re":6,"Os":6,"Ir":6,"Pt":6,"Au":6,"Hg":6,"Pb":6,"Bi":6,"Th":7,"U":7,
}
GROUP = {  # column / group number (lanthanides ~3)
    "Li":1,"Be":2,"Na":1,"Mg":2,"Al":13,"K":1,"Ca":2,"Sc":3,"Ti":4,"V":5,
    "Cr":6,"Mn":7,"Fe":8,"Co":9,"Ni":10,"Cu":11,"Zn":12,"Ga":13,"Rb":1,
    "Sr":2,"Y":3,"Zr":4,"Nb":5,"Mo":6,"Ru":8,"Rh":9,"Pd":10,"Ag":11,"Cd":12,
    "In":13,"Sn":14,"Cs":1,"Ba":2,"La":3,"Ce":3,"Pr":3,"Nd":3,"Sm":3,"Eu":3,
    "Gd":3,"Tb":3,"Dy":3,"Ho":3,"Er":3,"Tm":3,"Yb":3,"Lu":3,"Hf":4,"Ta":5,
    "W":6,"Re":7,"Os":8,"Ir":9,"Pt":10,"Au":11,"Hg":12,"Pb":14,"Bi":15,
    "Th":3,"U":3,
}
METALS = set(EN.keys())
NONMETAL_BRACKET = {"O","Cl","Br","I","F","H","N","S","C"}

def parse_list(s):
    try:
        v = ast.literal_eval(s)
        return v if isinstance(v, list) else []
    except Exception:
        return []

def metal_elements(node_strs):
    out = []
    for t in node_strs:
        for el in re.findall(r"\[([A-Z][a-z]?)", t):
            if el in METALS:
                out.append(el)
    return out

# ─── Linker SMILES descriptors (rdkit-free, string heuristics) ───────────────
def linker_features(linker_strs):
    joined = " . ".join(linker_strs)
    arom_lc = sum(joined.count(c) for c in "cnos")      # lowercase = aromatic
    return dict(
        link_len        = len(joined),
        link_count      = len(linker_strs),
        link_aromatic   = arom_lc,
        link_ring       = len(re.findall(r"\d", joined)),    # ring-closure digits
        link_carboxyl   = joined.count("C(=O)[O-]") + joined.count("[O-]C(=O)")
                          + joined.count("[O-]C=O"),
        link_N          = joined.count("n") + joined.count("N"),
        link_O          = joined.count("o") + joined.count("O"),
        link_S          = joined.count("s") + joined.count("S"),
        link_halogen    = sum(joined.count(x) for x in ["F","Cl","Br","I"]),
        link_double     = joined.count("="),
        link_aromatic_N = joined.count("n"),
    )

# ─── Load ────────────────────────────────────────────────────────────────────
print("Reading qmof.csv …")
df = pd.read_csv(QMOF, low_memory=False)
df["bandgap"] = pd.to_numeric(df["outputs.pbe.bandgap"], errors="coerce")
df = df.dropna(subset=["bandgap"]).reset_index(drop=True)
print(f"  {len(df)} MOFs with PBE band gap")

GEO = {
    "natoms":"info.natoms", "pld":"info.pld", "lcd":"info.lcd",
    "density":"info.density", "volume":"info.volume",
    "spacegroup":"info.symmetry.spacegroup_number",
    "net_magmom":"outputs.pbe.net_magmom",
}
for c in GEO.values():
    df[c] = pd.to_numeric(df[c], errors="coerce")

# common metals → individual count columns
all_metals = []
node_lists = df["info.mofid.smiles_nodes"].apply(parse_list)
metal_lists = node_lists.apply(metal_elements)
from collections import Counter
metal_freq = Counter(m for lst in metal_lists for m in lst)
TOP_METALS = [m for m, _ in metal_freq.most_common(20)]
print(f"  top metals: {TOP_METALS}")

rows = []
link_lists = df["info.mofid.smiles_linkers"].apply(parse_list)
for i in range(len(df)):
    r = {}
    # geometry
    for k, c in GEO.items():
        r[k] = df.at[i, c]
    # metal block
    mlist = metal_lists.iloc[i]
    for m in TOP_METALS:
        r[f"metal_{m}"] = mlist.count(m)
    r["n_metal_atoms"] = len(mlist)
    r["n_metal_types"] = len(set(mlist))
    ens = [EN[m] for m in mlist if m in EN]
    pds = [PERIOD[m] for m in mlist if m in PERIOD]
    gps = [GROUP[m] for m in mlist if m in GROUP]
    r["metal_EN_mean"]     = np.mean(ens) if ens else 0.0
    r["metal_EN_max"]      = np.max(ens) if ens else 0.0
    r["metal_period_mean"] = np.mean(pds) if pds else 0.0
    r["metal_group_mean"]  = np.mean(gps) if gps else 0.0
    # linker block
    r.update(linker_features(link_lists.iloc[i]))
    rows.append(r)

feat = pd.DataFrame(rows)
feat = feat.fillna(feat.median(numeric_only=True))
feat["bandgap"] = df["bandgap"].values
feat["qmof_id"] = df["qmof_id"].values

# feature → group map
groups = {}
for k in GEO:                         groups[k] = "geometry"
for m in TOP_METALS:                  groups[f"metal_{m}"] = "metal"
for k in ["n_metal_atoms","n_metal_types","metal_EN_mean","metal_EN_max",
          "metal_period_mean","metal_group_mean"]: groups[k] = "metal"
for k in feat.columns:
    if k.startswith("link_"):         groups[k] = "linker"

FEATURES = [c for c in feat.columns if c not in ("bandgap","qmof_id")]
X = feat[FEATURES].astype(float).values
y = feat["bandgap"].astype(float).values
print(f"  design matrix: {X.shape[0]} × {X.shape[1]} features "
      f"({sum(v=='geometry' for v in groups.values())} geo / "
      f"{sum(v=='metal' for v in groups.values())} metal / "
      f"{sum(v=='linker' for v in groups.values())} linker)")

# ─── Train + 5-fold CV ───────────────────────────────────────────────────────
PARAMS = dict(n_estimators=600, max_depth=6, learning_rate=0.03,
              subsample=0.8, colsample_bytree=0.8, random_state=42,
              tree_method="hist", verbosity=0)
model = XGBRegressor(**PARAMS)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
y_cv = cross_val_predict(model, X, y, cv=kf)
metrics = dict(
    cv_r2=float(r2_score(y, y_cv)),
    cv_mae=float(mean_absolute_error(y, y_cv)),
    cv_rmse=float(np.sqrt(((y - y_cv) ** 2).mean())),
    n=len(y), n_features=len(FEATURES),
)
print(f"\nXGBoost  CV-5  R²={metrics['cv_r2']:.3f}  "
      f"MAE={metrics['cv_mae']:.3f} eV  RMSE={metrics['cv_rmse']:.3f} eV")

model.fit(X, y)

feat.to_csv(os.path.join(OUT, "features.csv"), index=False)
model.save_model(os.path.join(OUT, "xgb_model.json"))
with open(os.path.join(OUT, "cv_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
with open(os.path.join(OUT, "feature_groups.json"), "w") as f:
    json.dump({"groups": groups, "features": FEATURES,
               "top_metals": TOP_METALS}, f, indent=2)
# store CV predictions for the parity plot
pd.DataFrame({"y_true": y, "y_pred_cv": y_cv}).to_csv(
    os.path.join(OUT, "cv_predictions.csv"), index=False)
print(f"Saved → {OUT}/")
