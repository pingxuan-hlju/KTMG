import torch
from torch import nn
from models.M3Tf import M3T

class M3tmb(nn.Module):
    def __init__(self, num_classes=2, cat_dim=64, num_dim=11, **kwargs):
        super().__init__()
        self.m3t = M3T(num_classes=num_classes,cat_dim=cat_dim,num_dim=num_dim,**kwargs)
        self.classs = nn.Linear(self.m3t.output_dim,num_classes)

    def forward(self,x,oneHot,num):
        return self.classs(self.m3t(x,oneHot,num))
