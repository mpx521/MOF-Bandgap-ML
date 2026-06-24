"""
Evaluate the trained multi-task CGCNN on the held-out test set.

Loads out/best_model.pt, reconstructs the SAME seeded 80/10/10 split as train.py,
and writes per-target metrics, parity plots, and a predictions CSV.
"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from torch_geometric.loader import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from model import MultiTaskCGCNN

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE, OUT = os.path.join(BASE, "cache"), os.path.join(BASE, "out")
TARGETS = ["bandgap", "pld", "vf"]
UNITS = {"bandgap": "eV", "pld": "Å", "vf": "-"}
SEED, BATCH = 42, 64

def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def main():
    dev = get_device(); print("device:", dev)
    blob = torch.load(os.path.join(CACHE, "graphs.pt"), weights_only=False)
    graphs = blob["graphs"]; node_dim, edge_dim = blob["node_dim"], blob["edge_dim"]

    # identical split to train.py
    n = len(graphs)
    idx = np.random.RandomState(SEED).permutation(n)
    n_test = int(0.1 * n); n_val = int(0.1 * n)
    test = [graphs[i] for i in idx[:n_test]]
    print(f"test graphs: {len(test)}")

    ck = torch.load(os.path.join(OUT, "best_model.pt"), map_location=dev, weights_only=False)
    mean = torch.tensor(ck["mean"], dtype=torch.float32, device=dev)
    std  = torch.tensor(ck["std"],  dtype=torch.float32, device=dev)
    model = MultiTaskCGCNN(node_dim, edge_dim, atom_fea=64, n_conv=4,
                           h_fea=128, n_targets=3, dropout=0.0).to(dev)
    model.load_state_dict(ck["state_dict"]); model.eval()
    print(f"loaded checkpoint: epoch {ck['epoch']}, val {ck['val']:.4f}")

    sl = DataLoader(test, batch_size=BATCH)
    preds, trues, qids = [], [], []
    with torch.no_grad():
        for data in sl:
            data = data.to(dev)
            p = model(data) * std + mean
            preds.append(p.cpu().numpy()); trues.append(data.y.cpu().numpy())
            qids += list(data.qid)
    preds = np.vstack(preds); trues = np.vstack(trues)

    metrics = {}
    for j, t in enumerate(TARGETS):
        r2 = r2_score(trues[:, j], preds[:, j])
        mae = mean_absolute_error(trues[:, j], preds[:, j])
        rmse = mean_squared_error(trues[:, j], preds[:, j]) ** 0.5
        metrics[t] = {"R2": round(float(r2), 4), "MAE": round(float(mae), 4),
                      "RMSE": round(float(rmse), 4), "unit": UNITS[t]}
        print(f"TEST {t:8s}  R2={r2:.4f}  MAE={mae:.4f} {UNITS[t]}  RMSE={rmse:.4f}")
    metrics["_meta"] = {"n_test": len(test), "checkpoint_epoch": int(ck["epoch"]),
                        "val_norm_mse": round(float(ck["val"]), 4)}
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    dfp = pd.DataFrame({"qmof_id": qids})
    for j, t in enumerate(TARGETS):
        dfp[f"{t}_true"] = trues[:, j]; dfp[f"{t}_pred"] = preds[:, j]
    dfp.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for j, (t, ax) in enumerate(zip(TARGETS, axes)):
        ax.scatter(trues[:, j], preds[:, j], s=6, alpha=0.3, edgecolors="none")
        lo = min(trues[:, j].min(), preds[:, j].min())
        hi = max(trues[:, j].max(), preds[:, j].max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel(f"DFT/Zeo++  {t} ({UNITS[t]})")
        ax.set_ylabel(f"CGCNN  {t} ({UNITS[t]})")
        ax.set_title(f"{t}:  R²={metrics[t]['R2']}  MAE={metrics[t]['MAE']} {UNITS[t]}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "parity_all.png"), dpi=200); plt.close()
    print("wrote metrics.json, test_predictions.csv, parity_all.png")

if __name__ == "__main__":
    main()
