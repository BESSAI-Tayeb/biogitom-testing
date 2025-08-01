import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv
from torch.nn import Linear, Sequential, PReLU



# === GCN Model ===
class GCN_mod(nn.Module):
    """Multi-layer GCN"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(GCN_mod, self).__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, output_dim))
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
        return x

# === GIN Model ===
class GIN_mod(nn.Module):
    """Multi-layer GIN"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(GIN_mod, self).__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                nn_seq = Sequential(Linear(input_dim, hidden_dim), PReLU(hidden_dim))
            elif i == num_layers - 1:
                nn_seq = Sequential(Linear(hidden_dim, output_dim), PReLU(output_dim))
            else:
                nn_seq = Sequential(Linear(hidden_dim, hidden_dim), PReLU(hidden_dim))
            self.convs.append(GINConv(nn_seq))
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
        return x

# === MLP Model (baseline) ===
class MLP_mod(nn.Module):
    """Simple MLP for node embeddings (no graph structure)"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(MLP_mod, self).__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            layers.append(Linear(in_dim, out_dim))
            if i != num_layers - 1:
                layers.append(PReLU(out_dim))
        self.mlp = Sequential(*layers)
    def forward(self, x, edge_index=None):
        return self.mlp(x)
