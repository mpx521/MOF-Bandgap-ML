"""
Multi-task CGCNN (Xie & Grossman, PRL 120, 145301, 2018) in PyTorch Geometric.

Shared crystal-graph encoder + 3 regression heads:
  bandgap (eV), PLD (A), VF (void fraction).

Architecture:
  embed node 92 -> ATOM_FEA
  N x CGConv interaction layers (edge-gated convolution, the original CGCNN conv)
  global mean pool -> shared MLP
  3 independent linear heads
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


class CGConv(nn.Module):
    """Original CGCNN convolution: gated update with sigmoid filter + softplus core."""
    def __init__(self, atom_fea, edge_fea):
        super().__init__()
        self.lin = nn.Linear(2 * atom_fea + edge_fea, 2 * atom_fea)
        self.bn_edge = nn.BatchNorm1d(2 * atom_fea)
        self.bn_node = nn.BatchNorm1d(atom_fea)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index          # message flows src -> dst
        z = torch.cat([x[dst], x[src], edge_attr], dim=1)
        z = self.bn_edge(self.lin(z))
        filt, core = z.chunk(2, dim=1)
        msg = torch.sigmoid(filt) * F.softplus(core)
        # aggregate messages onto dst nodes
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, msg)
        return x + self.bn_node(agg)   # residual update (softplus applied after BN below)


class MultiTaskCGCNN(nn.Module):
    def __init__(self, node_dim, edge_dim, atom_fea=64, n_conv=4,
                 h_fea=128, n_targets=3, dropout=0.0):
        super().__init__()
        self.embed = nn.Linear(node_dim, atom_fea)
        self.convs = nn.ModuleList([CGConv(atom_fea, edge_dim) for _ in range(n_conv)])
        self.conv_to_fc = nn.Sequential(
            nn.Linear(atom_fea, h_fea), nn.Softplus())
        self.shared = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(h_fea, h_fea), nn.Softplus())
        self.heads = nn.ModuleList([nn.Linear(h_fea, 1) for _ in range(n_targets)])

    def forward(self, data):
        x = self.embed(data.x)
        for conv in self.convs:
            x = F.softplus(conv(x, data.edge_index, data.edge_attr))
        x = global_mean_pool(x, data.batch)
        x = self.conv_to_fc(x)
        x = self.shared(x)
        return torch.cat([h(x) for h in self.heads], dim=1)   # (B, n_targets)
