import torch
from torch.nn import Linear, ModuleList, PReLU
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from torch_geometric.typing import Adj, OptTensor
import math

class GTN(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=1, dropout=0.0):
        super().__init__(node_dim=0, aggr='add')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout

        self.lin_key = Linear(in_channels, heads * out_channels)
        self.lin_query = Linear(in_channels, heads * out_channels)
        self.lin_value = Linear(in_channels, heads * out_channels)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_key.reset_parameters()
        self.lin_query.reset_parameters()
        self.lin_value.reset_parameters()

    def forward(self, x, edge_index):
        query = self.lin_query(x).view(-1, self.heads, self.out_channels)
        key = self.lin_key(x).view(-1, self.heads, self.out_channels)
        value = self.lin_value(x).view(-1, self.heads, self.out_channels)

        out = self.propagate(edge_index, query=query, key=key, value=value)
        return out.mean(dim=1)

    def message(self, query_i, key_j, value_j, index):
        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.out_channels)
        alpha = softmax(alpha, index)
        alpha = torch.nn.functional.dropout(alpha, p=self.dropout, training=self.training)
        return value_j * alpha.view(-1, self.heads, 1)
