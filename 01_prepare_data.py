"""
QMOF band-gap GNN — Step 1 : data preparation
=============================================
Reads the QMOF database (downloaded from Figshare, the same dataset behind the
Materials Project MOF Explorer) and turns each crystal structure into a graph
for GNN training.

Reads   : qmof_database/qmof.csv               (qmof_id, formula, PBE band gap)
          qmof_database/qmof_structure_data.json (pymatgen Structure dicts)
Writes  : processed/graphs.pt   list of torch_geometric Data objects
          processed/labels.csv  qmof_id, formula, bandgap  (the records kept)

Graph construction (CGCNN-style):
  node  = atom, feature = one-hot of atomic number (Z ≤ 100)
  edge  = bond if interatomic distance < CUTOFF (periodic), with a Gaussian-
          expanded distance as the edge attribute.
"""

import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from pymatgen.core import Structure

# ─── Config ──────────────────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
QMOF_DIR = os.path.join(BASE, "qmof_database")
OUT_DIR  = os.path.join(BASE, "processed")
os.makedirs(OUT_DIR, exist_ok=True)

GAP_COL    = "outputs.pbe.bandgap"   # PBE band gap (eV)
CUTOFF     = 6.0                     # neighbour cutoff (Å)
MAX_NBR    = 12                      # keep at most this many nearest neighbours
MAX_Z      = 100                     # atomic-number range for one-hot
GAUSS_N    = 40                      # Gaussian bins for edge distance
GAUSS_MAX  = CUTOFF
N_LIMIT    = int(os.environ.get("QMOF_N", "4000"))   # how many MOFs to process
                                                     # (set QMOF_N=0 for all 20k)

# ─── Gaussian distance expansion ─────────────────────────────────────────────
_centres = np.linspace(0.0, GAUSS_MAX, GAUSS_N)
_width   = (_centres[1] - _centres[0])

def gaussian_expand(dists):
    return np.exp(-((dists[:, None] - _centres[None, :]) ** 2) / _width ** 2)

# ─── Structure → graph ───────────────────────────────────────────────────────
def structure_to_graph(struct, y):
    z = np.array([site.specie.Z for site in struct], dtype=np.int64)
    if z.max() > MAX_Z:
        return None
    # node features: one-hot atomic number
    x = np.zeros((len(z), MAX_Z), dtype=np.float32)
    x[np.arange(len(z)), z - 1] = 1.0

    # periodic neighbours
    all_nbrs = struct.get_all_neighbors(CUTOFF)
    src, dst, dist = [], [], []
    for i, nbrs in enumerate(all_nbrs):
        nbrs = sorted(nbrs, key=lambda n: n[1])[:MAX_NBR]
        for n in nbrs:
            src.append(i); dst.append(n[2]); dist.append(n[1])
    if not src:                       # isolated / pathological cell
        return None

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr  = torch.tensor(gaussian_expand(np.array(dist)), dtype=torch.float32)
    return Data(
        x=torch.tensor(x),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([y], dtype=torch.float32),
    )

# ─── Load labels ─────────────────────────────────────────────────────────────
print("Reading qmof.csv …")
df = pd.read_csv(os.path.join(QMOF_DIR, "qmof.csv"),
                 usecols=["qmof_id", "info.formula", GAP_COL])
df = df.rename(columns={"info.formula": "formula", GAP_COL: "bandgap"})
df["bandgap"] = pd.to_numeric(df["bandgap"], errors="coerce")
df = df.dropna(subset=["bandgap"]).reset_index(drop=True)
print(f"  {len(df)} MOFs with a PBE band gap")

# ─── Load structures (indexed by qmof_id) ────────────────────────────────────
print("Reading structure JSON …")
with open(os.path.join(QMOF_DIR, "qmof_structure_data.json")) as f:
    struct_records = json.load(f)
struct_map = {r["qmof_id"]: r["structure"] for r in struct_records}

# ─── Build graphs ────────────────────────────────────────────────────────────
if N_LIMIT and N_LIMIT < len(df):
    df = df.sample(n=N_LIMIT, random_state=42).reset_index(drop=True)
    print(f"  processing a random subset of {N_LIMIT} MOFs "
          f"(set QMOF_N=0 to use all)")

graphs, kept = [], []
for i, row in df.iterrows():
    sd = struct_map.get(row["qmof_id"])
    if sd is None:
        continue
    try:
        g = structure_to_graph(Structure.from_dict(sd), float(row["bandgap"]))
    except Exception:
        g = None
    if g is None:
        continue
    graphs.append(g)
    kept.append(row)
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(df)} processed, {len(graphs)} graphs built")

labels = pd.DataFrame(kept).reset_index(drop=True)
torch.save(graphs, os.path.join(OUT_DIR, "graphs.pt"))
labels.to_csv(os.path.join(OUT_DIR, "labels.csv"), index=False)

print(f"\nDone. {len(graphs)} graphs saved → {OUT_DIR}/graphs.pt")
print(f"node feature dim = {MAX_Z}, edge feature dim = {GAUSS_N}")
print(f"band gap range: {labels['bandgap'].min():.2f} – "
      f"{labels['bandgap'].max():.2f} eV  (mean {labels['bandgap'].mean():.2f})")
