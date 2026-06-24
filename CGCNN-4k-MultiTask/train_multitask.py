"""
QMOF multi-task CGCNN (4000 samples, test=600) — band gap, PLD, VF
=================================================================
Identical setup to the single-target 02_train_gnn.py (Huber/SmoothL1 loss,
per-epoch MAE logging, CGCNN HIDDEN=128/N_CONV=3, AdamW lr=8e-3,
CosineAnnealing, 30 epochs, 70/15/15 split, seed 42). ONLY change: the head
outputs 3 targets instead of 1, the target tensor is 3-dim, and metrics/MAE
are tracked per target.

Reuses the already-built ../processed/graphs.pt (4000 graphs, same order as
labels3.csv) and replaces each graph's .y with [bandgap, pld, vf].

Writes (results/):
  history.csv          per-epoch train/val loss + per-target val MAE
  test_predictions.csv qmof_id + {t}_true/{t}_pred for the 600-sample test set
  metrics.json         per-target test R2/MAE/RMSE
  model.pt             best weights (by mean normalised val MAE)
"""
import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ─── Config (unchanged from single-target) ───────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
PROC    = os.path.join(BASE, "..", "processed")     # reuse the 4000-graph cache
OUT     = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

TARGETS = ["bandgap", "pld", "vf"]
UNITS   = {"bandgap": "eV", "pld": "Å", "vf": ""}
NT      = len(TARGETS)

EPOCHS    = int(os.environ.get("QMOF_EPOCHS", "30"))
BATCH     = int(os.environ.get("QMOF_BATCH", "128"))
LR        = 8e-3
HIDDEN    = 128
N_CONV    = 3
SEED      = 42

torch.manual_seed(SEED); np.random.seed(SEED)
_dev = os.environ.get("QMOF_DEVICE", "cpu")
DEVICE = (_dev if _dev in ("cpu", "mps", "cuda") else "cpu")
torch.set_num_threads(max(1, os.cpu_count() - 1))
print(f"Device: {DEVICE}  (threads={torch.get_num_threads()})")

# ─── CGCNN convolution (unchanged) ───────────────────────────────────────────
class CGConv(nn.Module):
    """Edge-gated convolution (Xie & Grossman, PRL 2018)."""
    def __init__(self, node_dim, edge_dim):
        super().__init__()
        self.lin_f = nn.Linear(2 * node_dim + edge_dim, node_dim)
        self.lin_s = nn.Linear(2 * node_dim + edge_dim, node_dim)
        self.bn    = nn.BatchNorm1d(node_dim)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        z = torch.cat([x[src], x[dst], edge_attr], dim=1)
        msg = torch.sigmoid(self.lin_f(z)) * F.softplus(self.lin_s(z))
        out = torch.zeros_like(x).index_add_(0, dst, msg)
        return x + self.bn(out)

class CGCNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden=HIDDEN, n_conv=N_CONV, n_targets=NT):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)
        self.edge  = nn.Linear(edge_in, hidden)
        self.convs = nn.ModuleList([CGConv(hidden, hidden) for _ in range(n_conv)])
        self.head  = nn.Sequential(
            nn.Linear(hidden, hidden), nn.Softplus(),
            nn.Linear(hidden, hidden // 2), nn.Softplus(),
            nn.Linear(hidden // 2, n_targets),     # only change: 1 -> n_targets
        )

    def forward(self, data):
        x  = F.softplus(self.embed(data.x))
        ea = F.softplus(self.edge(data.edge_attr))
        for conv in self.convs:
            x = conv(x, data.edge_index, ea)
        g = global_mean_pool(x, data.batch)
        return self.head(g)                        # (B, n_targets)

# ─── Load data: reuse graphs.pt, attach 3-dim targets ────────────────────────
print("Loading graphs …")
graphs = torch.load(os.path.join(PROC, "graphs.pt"), weights_only=False)
lab = pd.read_csv(os.path.join(BASE, "labels3.csv"))
assert len(graphs) == len(lab), f"{len(graphs)} graphs vs {len(lab)} labels"
Y = lab[TARGETS].to_numpy(dtype=np.float32)
for g, yrow in zip(graphs, Y):
    g.y = torch.tensor(yrow, dtype=torch.float32).view(1, NT)
print(f"  {len(graphs)} graphs, {NT} targets")

idx = np.arange(len(graphs))
tr_idx, te_idx = train_test_split(idx, test_size=0.15, random_state=SEED)
tr_idx, va_idx = train_test_split(tr_idx, test_size=0.1765, random_state=SEED)  # ~0.7/0.15/0.15
print(f"  train {len(tr_idx)} | val {len(va_idx)} | test {len(te_idx)}")

# standardise each target on the training set
y_all  = Y.copy()
y_mean = y_all[tr_idx].mean(0)
y_std  = y_all[tr_idx].std(0)
ym = torch.tensor(y_mean, device=DEVICE); ys = torch.tensor(y_std, device=DEVICE)
for g in graphs:
    g.y = (g.y - torch.tensor(y_mean)) / torch.tensor(y_std)

mk = lambda ids, shuf: DataLoader([graphs[i] for i in ids], batch_size=BATCH, shuffle=shuf)
tr_loader, va_loader, te_loader = mk(tr_idx, True), mk(va_idx, False), mk(te_idx, False)

# ─── Train (unchanged loop; MAE now per target) ──────────────────────────────
node_in = graphs[0].x.shape[1]
edge_in = graphs[0].edge_attr.shape[1]
model = CGCNN(node_in, edge_in).to(DEVICE)
opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
lossf = nn.SmoothL1Loss()                          # Huber loss, unchanged

def run(loader, train):
    model.train() if train else model.eval()
    tot, n, preds, trues = 0.0, 0, [], []
    for data in loader:
        data = data.to(DEVICE)
        if train: opt.zero_grad()
        with torch.set_grad_enabled(train):
            out  = model(data)
            loss = lossf(out, data.y)
            if train:
                loss.backward(); opt.step()
        tot += loss.item() * data.num_graphs; n += data.num_graphs
        preds.append(out.detach().cpu().numpy()); trues.append(data.y.cpu().numpy())
    preds = np.concatenate(preds) * y_std + y_mean
    trues = np.concatenate(trues) * y_std + y_mean
    mae = np.abs(preds - trues).mean(0)            # per-target MAE (original units)
    return tot / n, mae

print(f"\nTraining multi-task CGCNN for {EPOCHS} epochs …")
hist, best_val, best_state = [], np.inf, None
for ep in range(1, EPOCHS + 1):
    tr_loss, tr_mae = run(tr_loader, True)
    va_loss, va_mae = run(va_loader, False)
    sched.step()
    # selection metric: mean of per-target MAE in standardised units (fair across targets)
    va_mae_norm = float((va_mae / y_std).mean())
    rec = dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss, val_mae_norm=va_mae_norm)
    for j, t in enumerate(TARGETS):
        rec[f"train_mae_{t}"] = tr_mae[j]; rec[f"val_mae_{t}"] = va_mae[j]
    hist.append(rec)
    if va_mae_norm < best_val:
        best_val = va_mae_norm
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep % 5 == 0 or ep == 1:
        s = "  ".join(f"{t}={va_mae[j]:.3f}{UNITS[t]}" for j, t in enumerate(TARGETS))
        print(f"  epoch {ep:3d}  val_MAE  {s}")

# ─── Test with best model ────────────────────────────────────────────────────
model.load_state_dict(best_state); model.eval()
preds, trues = [], []
with torch.no_grad():
    for data in te_loader:
        data = data.to(DEVICE)
        preds.append(model(data).cpu().numpy()); trues.append(data.y.cpu().numpy())
preds = np.concatenate(preds) * y_std + y_mean
trues = np.concatenate(trues) * y_std + y_mean

te_ids = [graphs[i].qid if hasattr(graphs[i], "qid") else lab.iloc[i]["qmof_id"] for i in te_idx]
metrics = {"_meta": {"n_test": int(len(te_idx)), "n_total": len(graphs), "epochs": EPOCHS}}
for j, t in enumerate(TARGETS):
    metrics[t] = dict(
        test_r2  = float(r2_score(trues[:, j], preds[:, j])),
        test_mae = float(mean_absolute_error(trues[:, j], preds[:, j])),
        test_rmse= float(np.sqrt(((trues[:, j] - preds[:, j]) ** 2).mean())),
        unit=UNITS[t])

pd.DataFrame(hist).to_csv(os.path.join(OUT, "history.csv"), index=False)
dfp = pd.DataFrame({"qmof_id": te_ids})
for j, t in enumerate(TARGETS):
    dfp[f"{t}_true"] = trues[:, j]; dfp[f"{t}_pred"] = preds[:, j]
dfp.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
torch.save(best_state, os.path.join(OUT, "model.pt"))

print("\nTest set (n=%d):" % len(te_idx))
for t in TARGETS:
    m = metrics[t]
    print(f"  {t:8s}  R2={m['test_r2']:.3f}  MAE={m['test_mae']:.3f} {m['unit']}  RMSE={m['test_rmse']:.3f}")
print(f"Saved → {OUT}/")
