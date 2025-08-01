import torch
from torch.nn import Linear, PReLU, Sequential
from torch_geometric.nn import GCNConv

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super(GCN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels))

        self.activations = torch.nn.ModuleList([PReLU() for _ in range(num_layers)])

    def forward(self, x, edge_index):
        for conv, activation in zip(self.convs, self.activations):
            x = activation(conv(x, edge_index))
        return x
