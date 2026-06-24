"""
Build CGCNN crystal graphs from QMOF CIFs and cache them as a single .pt file.

CGCNN graph (Xie & Grossman, PRL 2018):
  - nodes  = atoms, features = 92-dim element one-hot (atom_init, original CGCNN)
  - edges  = up to MAX_NBR nearest neighbours within RADIUS (Angstrom)
  - edge attr = Gaussian distance expansion (DMIN..RADIUS, step STEP)

Reads : cifs/*.cif, labels.csv
Writes: cache/atom_init.json
        cache/graphs.pt   (list of torch_geometric Data objects)
"""
import os, json, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")   # avoid thread oversubscription in workers
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from pymatgen.core import Structure
import multiprocessing as mp

BASE = os.path.dirname(os.path.abspath(__file__))
CIFDIR = os.path.join(BASE, "cifs")
CACHE  = os.path.join(BASE, "cache")
os.makedirs(CACHE, exist_ok=True)

RADIUS  = 8.0    # neighbour cutoff (A)
MAX_NBR = 12     # max neighbours per atom
DMIN    = 0.0
STEP    = 0.2    # Gaussian filter step -> (8-0)/0.2 = 40 edge features

# ---- atom_init: 92-element one-hot by atomic number ----------------------------
def build_atom_init():
    d = {str(z): [1.0 if i == z - 1 else 0.0 for i in range(92)] for z in range(1, 93)}
    with open(os.path.join(CACHE, "atom_init.json"), "w") as f:
        json.dump(d, f)
    return {z: np.eye(92, dtype=np.float32)[z - 1] for z in range(1, 93)}

# built once in the main process; inherited by fork workers
AINIT = {z: np.eye(92, dtype=np.float32)[z - 1] for z in range(1, 93)}

# ---- Gaussian distance expansion ----------------------------------------------
_FILTER = np.arange(DMIN, RADIUS + STEP, STEP)
_VAR = STEP
def gauss_expand(dists):
    d = np.array(dists)[:, None]
    return np.exp(-(d - _FILTER[None, :]) ** 2 / _VAR ** 2).astype(np.float32)

def cif_to_graph(args):
    qid, cifpath = args
    try:
        st = Structure.from_file(cifpath)
        n = len(st)
        if n == 0:
            return qid, None
        # node features
        x = np.stack([AINIT[s.specie.Z] for s in st]).astype(np.float32)
        # neighbours
        all_nbrs = st.get_all_neighbors(RADIUS, include_index=True)
        src, dst, edist = [], [], []
        for i, nbrs in enumerate(all_nbrs):
            nbrs = sorted(nbrs, key=lambda nb: nb[1])[:MAX_NBR]
            for nb in nbrs:
                src.append(i); dst.append(nb[2]); edist.append(nb[1])
        if len(src) == 0:
            return qid, None
        edge_index = np.vstack([src, dst]).astype(np.int64)
        edge_attr = gauss_expand(edist)
        data = Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_attr),
        )
        data.qid = qid
        return qid, data
    except Exception as e:
        return qid, None

def main():
    build_atom_init()  # write atom_init.json once, in the main process
    lab = pd.read_csv(os.path.join(BASE, "labels.csv"))
    jobs = [(q, os.path.join(CIFDIR, q + ".cif")) for q in lab["qmof_id"]]
    nproc = max(1, (os.cpu_count() or 2) - 1)
    print(f"building {len(jobs)} graphs with {nproc} fork workers ...", flush=True)

    results = {}
    failed = []
    ctx = mp.get_context("fork")          # fork inherits AINIT, avoids spawn re-import hang
    with ctx.Pool(processes=nproc) as pool:
        for k, (qid, data) in enumerate(pool.imap_unordered(cif_to_graph, jobs, chunksize=16)):
            if data is None:
                failed.append(qid)
            else:
                results[qid] = data
            if (k + 1) % 1000 == 0:
                print(f"  {k+1}/{len(jobs)} done, {len(failed)} failed", flush=True)
    print(f"built {len(results)} graphs, {len(failed)} failed", flush=True)

    # keep label order, drop failures
    lab = lab[lab["qmof_id"].isin(results)].reset_index(drop=True)
    graphs = []
    y = []
    for _, row in lab.iterrows():
        d = results[row["qmof_id"]]
        d.y = torch.tensor([[row["bandgap"], row["pld"], row["vf"]]], dtype=torch.float32)
        graphs.append(d)
    torch.save({"graphs": graphs, "qids": lab["qmof_id"].tolist(),
                "edge_dim": graphs[0].edge_attr.shape[1],
                "node_dim": graphs[0].x.shape[1]},
               os.path.join(CACHE, "graphs.pt"))
    lab.to_csv(os.path.join(BASE, "labels_used.csv"), index=False)
    print(f"saved cache/graphs.pt  ({len(graphs)} graphs, "
          f"node_dim={graphs[0].x.shape[1]}, edge_dim={graphs[0].edge_attr.shape[1]})")

if __name__ == "__main__":
    main()
