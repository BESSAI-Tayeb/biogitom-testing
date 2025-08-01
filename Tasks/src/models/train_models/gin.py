import torch
from torch.nn import Linear, Sequential, PReLU
from torch_geometric.nn import MessagePassing

class GIN(MessagePassing):
    def __init__(self, in_channels, out_channels, eps=0.0, train_eps=False):
        super().__init__(aggr='add')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.initial_eps = eps
        self.train_eps = train_eps

        self.nn = Sequential(
            Linear(in_channels, out_channels),
            PReLU(),
            Linear(out_channels, out_channels),
            PReLU()
        )

        if train_eps:
            self.eps = torch.nn.Parameter(torch.empty(1))
        else:
            self.register_buffer('eps', torch.empty(1))

        self.reset_parameters()

    def reset_parameters(self):
        self.nn[0].reset_parameters()
        self.nn[2].reset_parameters()
        if self.train_eps:
            self.eps.data.fill_(self.initial_eps)

    def forward(self, x, edge_index):
        out = self.propagate(edge_index, x=x)
        return self.nn((1 + self.eps) * x + out)

    def message(self, x_j):
        return x_j
