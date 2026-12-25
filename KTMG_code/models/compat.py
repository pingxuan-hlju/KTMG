import torch
from torch import nn
from torch.nn.init import trunc_normal_

def to_2tuple(x):
    return x if isinstance(x, (tuple, list)) else (x, x)

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = float(drop_prob or 0.)
    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x
        keep = 1-self.drop_prob
        if keep <= 0:
            return torch.zeros_like(x)
        shape = (x.shape[0],)+(1,)*(x.ndim-1)
        return x * x.new_empty(shape).bernoulli_(keep) / keep
