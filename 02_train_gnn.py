"""
QMOF band-gap GNN — Step 2 : train a CGCNN-style graph network
==============================================================
Structure → graph (step 1) → GNN representation → band-gap regression.

Reads   : processed/graphs.pt , processed/labels.csv   (from 01_prepare_data.py)
Writes  : results/history.csv   per-epoch train/val loss + val MAE
          results/test_predictions.csv   y_true, y_pred on the held-out test set
          results/metrics.json   final test R²/MAE/RMSE
          results/model.pt       trained weights

Model: CGCNN — edge-conditioned graph-convolution layers + global mean pooling
+ MLP head. Trains on CPU/MPS (Apple Silicon) automatically.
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

# ─── Config ──────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
PROC    = os.path.join(BASE, "processed")
OUT     = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

EPOCHS    = int(os.environ.get("QMOF_EPOCHS", "30"))
BATCH     = int(os.environ.get("QMOF_BATCH", "128"))
LR        = 8e-3
HIDDEN    = 128
N_CONV    = 3
SEED      = 42

torch.manual_seed(SEED); np.random.seed(SEED)
# CPU is faster than MPS for these small sparse graph convolutions; allow
# override via QMOF_DEVICE if a real CUDA GPU is present.
_dev = os.environ.get("QMOF_DEVICE", "cpu")
DEVICE = (_dev if _dev in ("cpu", "mps", "cuda")
          else "cpu")
torch.set_num_threads(max(1, os.cpu_count() - 1))
print(f"Device: {DEVICE}  (threads={torch.get_num_threads()})")

# ─── CGCNN convolution ───────────────────────────────────────────────────────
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
    def __init__(self, node_in, edge_in, hidden=HIDDEN, n_conv=N_CONV):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)
        self.edge  = nn.Linear(edge_in, hidden)
        self.convs = nn.ModuleList([CGConv(hidden, hidden) for _ in range(n_conv)])
        self.head  = nn.Sequential(
            nn.Linear(hidden, hidden), nn.Softplus(),
            nn.Linear(hidden, hidden // 2), nn.Softplus(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data):
        x  = F.softplus(self.embed(data.x))
        ea = F.softplus(self.edge(data.edge_attr))
        for conv in self.convs:
            x = conv(x, data.edge_index, ea)
        g = global_mean_pool(x, data.batch)
        return self.head(g).view(-1)

# ─── Load data ───────────────────────────────────────────────────────────────
print("Loading graphs …")
graphs = torch.load(os.path.join(PROC, "graphs.pt"), weights_only=False)
print(f"  {len(graphs)} graphs")

idx = np.arange(len(graphs))
tr_idx, te_idx = train_test_split(idx, test_size=0.15, random_state=SEED)
tr_idx, va_idx = train_test_split(tr_idx, test_size=0.1765, random_state=SEED)  # ~0.7/0.15/0.15
print(f"  train {len(tr_idx)} | val {len(va_idx)} | test {len(te_idx)}")

# standardise target on the training set
y_all  = np.array([float(g.y) for g in graphs])
y_mean, y_std = y_all[tr_idx].mean(), y_all[tr_idx].std()
for g in graphs:
    g.y = (g.y - y_mean) / y_std

mk = lambda ids, shuf: DataLoader([graphs[i] for i in ids], batch_size=BATCH, shuffle=shuf)
tr_loader, va_loader, te_loader = mk(tr_idx, True), mk(va_idx, False), mk(te_idx, False)

# ─── Train ───────────────────────────────────────────────────────────────────
node_in = graphs[0].x.shape[1]
edge_in = graphs[0].edge_attr.shape[1]
model = CGCNN(node_in, edge_in).to(DEVICE)
opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
lossf = nn.SmoothL1Loss()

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
    return tot / n, mean_absolute_error(trues, preds)

print(f"\nTraining CGCNN for {EPOCHS} epochs …")
hist, best_val, best_state = [], np.inf, None
for ep in range(1, EPOCHS + 1):
    tr_loss, tr_mae = run(tr_loader, True)
    va_loss, va_mae = run(va_loader, False)
    sched.step()
    hist.append(dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss,
                     train_mae=tr_mae, val_mae=va_mae))
    if va_mae < best_val:
        best_val = va_mae
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep % 5 == 0 or ep == 1:
        print(f"  epoch {ep:3d}  train_MAE={tr_mae:.3f}  val_MAE={va_mae:.3f} eV")

# ─── Test with best model ────────────────────────────────────────────────────
model.load_state_dict(best_state)
model.eval()
preds, trues = [], []
with torch.no_grad():
    for data in te_loader:
        data = data.to(DEVICE)
        preds.append(model(data).cpu().numpy())
        trues.append(data.y.cpu().numpy())
preds = np.concatenate(preds) * y_std + y_mean
trues = np.concatenate(trues) * y_std + y_mean

metrics = dict(
    test_r2  = float(r2_score(trues, preds)),
    test_mae = float(mean_absolute_error(trues, preds)),
    test_rmse= float(np.sqrt(((trues - preds) ** 2).mean())),
    n_test   = int(len(trues)), n_total = len(graphs),
    best_val_mae = float(best_val), epochs = EPOCHS,
)

pd.DataFrame(hist).to_csv(os.path.join(OUT, "history.csv"), index=False)
pd.DataFrame({"y_true": trues, "y_pred": preds}).to_csv(
    os.path.join(OUT, "test_predictions.csv"), index=False)
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
torch.save(best_state, os.path.join(OUT, "model.pt"))

print(f"\nTest  R²={metrics['test_r2']:.3f}  "
      f"MAE={metrics['test_mae']:.3f} eV  RMSE={metrics['test_rmse']:.3f} eV")
print(f"Saved → {OUT}/  (history.csv, test_predictions.csv, metrics.json, model.pt)")
