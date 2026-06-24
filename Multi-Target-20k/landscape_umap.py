"""
QMOF structural-landscape map coloured by band gap.
Encode each MOF by its 44 interpretable physico-chemical descriptors (geometry,
metal, linker), project to 2D with UMAP, and analyse which descriptors
characterise each band-gap regime.

Reads : Multi-Target-20k/out4/features.csv
Writes: out_landscape/embedding.csv  (qmof_id, UMAP1, UMAP2, Eg, ...)
        out_landscape/regime_fingerprint.csv (mean standardized descriptor per Eg bin)
"""
import os, warnings, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
import umap

BASE = "/Users/draw/Desktop/NTU/Material-Project-ML-MOF"
FEAT = os.path.join(BASE, "Multi-Target-20k", "out4", "features.csv")
OUT  = os.path.join(BASE, "Multi-Target-20k", "out_landscape")
os.makedirs(OUT, exist_ok=True)

LABELS = ["Eg", "PLD", "VF", "SA", "qmof_id"]
df = pd.read_csv(FEAT)
feat_cols = [c for c in df.columns if c not in LABELS]
print(f"{len(df)} MOFs, {len(feat_cols)} descriptors")

X = df[feat_cols].to_numpy(dtype=np.float32)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Xs = StandardScaler().fit_transform(X)

print("running UMAP (this takes a few minutes for 20k points) ...")
reducer = umap.UMAP(n_neighbors=30, min_dist=0.25, n_components=2,
                    metric="euclidean", random_state=42, verbose=True)
emb = reducer.fit_transform(Xs)

out = df[LABELS].copy()
out["UMAP1"] = emb[:, 0]; out["UMAP2"] = emb[:, 1]
out.to_csv(os.path.join(OUT, "embedding.csv"), index=False)
print("saved embedding.csv")

# band-gap regimes
bins   = [0, 1, 2, 3, 4, 100]
names  = ["0–1", "1–2", "2–3", "3–4", ">4"]
df["Eg_bin"] = pd.cut(df["Eg"], bins=bins, labels=names, include_lowest=True)

# standardized descriptor fingerprint per regime (z-scored across all MOFs)
Z = pd.DataFrame(StandardScaler().fit_transform(X), columns=feat_cols)
Z["Eg_bin"] = df["Eg_bin"].values
fp = Z.groupby("Eg_bin")[feat_cols].mean()
fp.to_csv(os.path.join(OUT, "regime_fingerprint.csv"))
print("saved regime_fingerprint.csv")
print("counts per regime:")
print(df["Eg_bin"].value_counts().sort_index().to_string())
