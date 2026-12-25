import torch
from torch import nn
from torch.nn import functional as F

class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, order=3):
        super().__init__()
        self.order = order
        step = 2.0 / grid_size
        knots = torch.arange(-order, grid_size + order + 1) * step - 1
        self.register_buffer("knots", knots)
        self.base = nn.Parameter(torch.empty(out_features, in_features))
        self.scale = nn.Parameter(torch.ones(out_features, in_features))
        self.coeff = nn.Parameter(torch.empty(out_features, in_features, grid_size + order))
        nn.init.xavier_uniform_(self.base)
        nn.init.normal_(self.coeff, std=0.02)

    def basis(self, x):
        x = x.unsqueeze(-1)
        k = self.knots
        b = ((x >= k[:-1]) & (x < k[1:])).to(x.dtype)
        for j in range(1, self.order + 1):
            b = ((x-k[:-(j+1)])/(k[j:-1]-k[:-(j+1)]) * b[..., :-1]
                 + (k[j+1:]-x)/(k[j+1:]-k[1:-j]) * b[..., 1:])
        return b

    def forward(self, x):
        return F.linear(F.silu(x), self.base) + torch.einsum(
            "bik,oik->bo", self.basis(x), self.coeff * self.scale.unsqueeze(-1))

class KAN(nn.Module):
    def __init__(self, layers_hidden):
        super().__init__()
        self.layers = nn.Sequential(*(KANLinear(a,b) for a,b in zip(layers_hidden, layers_hidden[1:])))
    def forward(self, x):
        return self.layers(x)
