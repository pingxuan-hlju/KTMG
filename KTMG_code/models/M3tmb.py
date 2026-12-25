import torch
import torch.nn as nn
import time
import math
from functools import partial
from typing import Optional, Callable
from torch import Tensor
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
import torch.nn.init as init
try:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_
except (ImportError, RuntimeError, AttributeError):
    from models.compat import DropPath, to_2tuple, trunc_normal_

# from models.M3T import M3T
# from models.M3TT import M3T
from models.M3Tf import M3T

# from models.dmambab import VSS
import numpy as np


def catnum_tensor(self, t, linear_encoder, batch_norm, attr, out_attr, in_shape):
    # self.nn_out = torch.nn.Linear(attr, int(attr/2))
    # t = linear_encoder(t.float())

    t = torch.reshape(t, [t.shape[0], attr, 1])  # [b,72,1]

    t = linear_encoder(t.float())

    t = batch_norm(t)

    # t = self.encoder_relu(t)
    silu = nn.SiLU()
    t = silu(t)

    # t = self.avg_pool1d(t)

    t = t.repeat(1, 1, np.prod(in_shape))  # [b,72,9]

    t = torch.reshape(t, [t.shape[0], out_attr, in_shape[0], in_shape[1], in_shape[2]])  # [b,72, 1, 3, 3]

    return t

class Attention(nn.Module):
    def __init__(self, input_dim):
        super(Attention, self).__init__()
        # 假设输入特征向量的维度是 input_dim
        # 这里我们不需要额外的层来处理输入，因为我们的重点是注意力机制
        # 但在实际应用中，您可能需要在注意力层之前或之后添加其他层

        # 定义可训练的注意力权重（这里我们假设它是一个标量，但可以根据需要调整）
        # 注意：使用 requires_grad=True 也可以，但 nn.Parameter 更适合这种情况
        self.attn_weight = nn.Parameter(torch.randn(1))  # 初始化为随机数

    def forward(self, x0, x1):
        # 确保输入在同一设备上
        device = next(self.parameters()).device
        x0 = x0.to(device)
        x1 = x1.to(device)

        # 计算注意力权重（通过 sigmoid 映射到 0 和 1 之间）
        attn = torch.sigmoid(self.attn_weight)
        alpha = attn
        beta = 1 - attn

        # 进行加权融合
        x = alpha * x1 + beta * x0

        # 在实际应用中，您可能希望在此之后添加更多层来处理融合后的特征
        # 但为了简洁起见，我们在这里直接返回融合结果
        return x





class M3tmb(nn.Module):
    def __init__(self, num_classes=2, cat_dim=64, num_dim=11, **kwargs):
        super().__init__()
        self.m3t = M3T(num_classes=num_classes,cat_dim=cat_dim,num_dim=num_dim,**kwargs)
        self.classs = nn.Linear(self.m3t.output_dim,num_classes)

    def forward(self,x,oneHot,num):
        return self.classs(self.m3t(x,oneHot,num))

# x = torch.randn(20,1, 1,27,50, 50).to("cuda")
# t = torch.randn(20, 71).to("cuda")
# z = torch.randn(20, 7).to("cuda")
# net = M3tmb(2).to("cuda")
# print(net(x,t,z).shape)