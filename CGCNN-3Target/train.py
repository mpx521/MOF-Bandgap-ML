"""
Train multi-task CGCNN on QMOF (bandgap, PLD, VF).

  - 80/10/10 train/val/test split (seeded)
  - per-target standardisation (fit on train only)
  - masked-less multi-task MSE on normalised targets (equal weights)
  - Adam + ReduceLROnPlateau, early stopping on val loss
  - MPS (Apple GPU) if available
Writes: out/best_model.pt, out/metrics.json, out/test_predictions.csv,
        out/parity_<target>.png, out/train_curve.png
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import MultiTaskCGCNN

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
OUT = os.path.join(BASE, "out")
os.makedirs(OUT, exist_ok=True)

TARGETS = ["bandgap", "pld", "vf"]
SEED = 42
BATCH = 64          # smaller batch eases MPS memory pressure
EPOCHS = 200
PATIENCE = 25
LR = 1e-3

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = get_device()
    print("device:", dev)

    blob = torch.load(os.path.join(CACHE, "graphs.pt"), weights_only=False)
    graphs = blob["graphs"]
    node_dim, edge_dim = blob["node_dim"], blob["edge_dim"]
    print(f"loaded {len(graphs)} graphs  node_dim={node_dim} edge_dim={edge_dim}")

    # split
    n = len(graphs)
    idx = np.random.RandomState(SEED).permutation(n)
    n_test = int(0.1 * n); n_val = int(0.1 * n)
    test_idx = idx[:n_test]; val_idx = idx[n_test:n_test+n_val]; train_idx = idx[n_test+n_val:]
    train = [graphs[i] for i in train_idx]
    val   = [graphs[i] for i in val_idx]
    test  = [graphs[i] for i in test_idx]
    print(f"train {len(train)}  val {len(val)}  test {len(test)}")

    # standardise targets on train
    ytr = torch.cat([g.y for g in train], dim=0).numpy()
    mean = ytr.mean(0); std = ytr.std(0)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=dev)
    std_t  = torch.tensor(std,  dtype=torch.float32, device=dev)
    print("target mean:", np.round(mean,3), "std:", np.round(std,3))

    tl = DataLoader(train, batch_size=BATCH, shuffle=True)
    vl = DataLoader(val,   batch_size=BATCH)
    sl = DataLoader(test,  batch_size=BATCH)

    model = MultiTaskCGCNN(node_dim, edge_dim, atom_fea=64, n_conv=4,
                           h_fea=128, n_targets=3, dropout=0.0).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    lossfn = nn.MSELoss()

    def run_epoch(loader, train_mode):
        model.train(train_mode)
        tot = 0.0; nb = 0
        for data in loader:
            data = data.to(dev)
            yt = (data.y - mean_t) / std_t
            if train_mode:
                opt.zero_grad()
            pred = model(data)
            loss = lossfn(pred, yt)
            if train_mode:
                loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        return tot / nb

    best = float("inf"); best_state = None; bad = 0
    hist = {"train": [], "val": []}
    mps_sync = (dev.type == "mps")
    ckpt_path = os.path.join(OUT, "best_model.pt")
    t0 = time.time()
    for ep in range(1, EPOCHS+1):
        tr = run_epoch(tl, True)
        with torch.no_grad():
            va = run_epoch(vl, False)
        sched.step(va)
        if mps_sync:
            torch.mps.empty_cache()      # release MPS memory each epoch (prevents slowdown/stall)
        hist["train"].append(tr); hist["val"].append(va)
        improved = va < best - 1e-4
        if improved:
            best = va
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            # checkpoint to disk immediately so a crash never loses the best model
            torch.save({"state_dict": best_state, "mean": mean, "std": std,
                        "node_dim": node_dim, "edge_dim": edge_dim,
                        "epoch": ep, "val": best}, ckpt_path)
            bad = 0
        else:
            bad += 1
        print(f"epoch {ep:3d}  train {tr:.4f}  val {va:.4f}  best {best:.4f}  "
              f"lr {opt.param_groups[0]['lr']:.1e}  {time.time()-t0:.0f}s"
              f"{'  *ckpt' if improved else ''}", flush=True)
        if bad >= PATIENCE:
            print(f"early stop at epoch {ep}", flush=True)
            break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "mean": mean, "std": std,
                "node_dim": node_dim, "edge_dim": edge_dim}, os.path.join(OUT, "best_model.pt"))

    # test predictions (denormalised)
    model.eval()
    preds = []; trues = []; qids = []
    with torch.no_grad():
        for data in sl:
            data = data.to(dev)
            p = model(data) * std_t + mean_t
            preds.append(p.cpu().numpy()); trues.append(data.y.cpu().numpy())
            qids += list(data.qid)
    preds = np.vstack(preds); trues = np.vstack(trues)

    from sklearn.metrics import r2_score, mean_absolute_error
    metrics = {}
    for j, t in enumerate(TARGETS):
        r2 = r2_score(trues[:,j], preds[:,j])
        mae = mean_absolute_error(trues[:,j], preds[:,j])
        metrics[t] = {"R2": round(float(r2),4), "MAE": round(float(mae),4)}
        print(f"TEST {t:8s}  R2={r2:.4f}  MAE={mae:.4f}")
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # predictions csv
    dfp = pd.DataFrame({"qmof_id": qids})
    for j, t in enumerate(TARGETS):
        dfp[f"{t}_true"] = trues[:,j]; dfp[f"{t}_pred"] = preds[:,j]
    dfp.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)

    # parity plots
    units = {"bandgap":"eV","pld":"Å","vf":"-"}
    for j, t in enumerate(TARGETS):
        plt.figure(figsize=(5,5))
        plt.scatter(trues[:,j], preds[:,j], s=6, alpha=0.3)
        lo = min(trues[:,j].min(), preds[:,j].min()); hi = max(trues[:,j].max(), preds[:,j].max())
        plt.plot([lo,hi],[lo,hi],'r--',lw=1)
        plt.xlabel(f"DFT/Zeo++ {t} ({units[t]})"); plt.ylabel(f"CGCNN {t} ({units[t]})")
        plt.title(f"{t}  R2={metrics[t]['R2']}  MAE={metrics[t]['MAE']}")
        plt.tight_layout(); plt.savefig(os.path.join(OUT, f"parity_{t}.png"), dpi=200); plt.close()

    plt.figure(figsize=(6,4))
    plt.plot(hist["train"], label="train"); plt.plot(hist["val"], label="val")
    plt.xlabel("epoch"); plt.ylabel("normalised MSE"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "train_curve.png"), dpi=200); plt.close()
    print("done. outputs in out/")

if __name__ == "__main__":
    main()
