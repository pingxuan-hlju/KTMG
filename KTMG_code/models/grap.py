import torch
from torch import nn
from torch.nn import functional as F

class CategorySensitiveGCN(nn.Module):
    """Node ordering: CT, then clinical."""
    def __init__(self, f=64, category_dim=8, layers=2):
        super().__init__()
        self.category = nn.Parameter(torch.randn(2, category_dim) * 0.02)
        self.layers = nn.ModuleList(nn.Linear(f+category_dim, f, bias=False) for _ in range(layers))

    def adjacency(self, z):
        norms = z.norm(dim=-1)
        a = ((z @ z.transpose(-1,-2)) /
             (norms.unsqueeze(-1)*norms.unsqueeze(-2)).clamp_min(1e-8)).clamp_min(0)
        eye = torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
        a = a * (1-eye) + eye
        inv = a.sum(-1).rsqrt()
        return a, inv.unsqueeze(-1)*a*inv.unsqueeze(-2)

    def forward(self, z, n_ct):
        a, norm = self.adjacency(z)
        ids = torch.arange(z.shape[1], device=z.device).ge(n_ct).long()
        e = self.category[ids].unsqueeze(0).expand(z.shape[0], -1, -1)
        for layer in self.layers:
            z = F.relu(layer(norm @ torch.cat((z,e), dim=-1)))
        return z
