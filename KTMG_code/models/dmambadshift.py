import time
import math
from functools import partial
from typing import Optional, Callable
from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
import torch.nn.init as init
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from initialize import *
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass

# an alternative for mamba_ssm (in which causal_conv1d is needed)
# try:
#     from selective_scan import selective_scan_fn as selective_scan_fn_v1
#     from selective_scan import selective_scan_ref as selective_scan_ref_v1
# except:
#     pass

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

def kaiming_init(layer):
    if isinstance(layer, nn.Conv3d) or isinstance(layer, nn.Conv2d):
        init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0)
    elif isinstance(layer, nn.Linear):
        init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0)

def init_weights(m, init_type='kaiming'):
    """
    Initializes weights of the given module.
    init_type: 'kaiming' or 'xavier'
    """
    if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Linear)):  # Check for convolutional or linear layers
        if init_type == 'kaiming':
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif init_type == 'xavier':
            nn.init.xavier_normal_(m.weight)
        else:
            raise ValueError(f"Unsupported init_type: {init_type}")

        if m.bias is not None:
            nn.init.constant_(m.bias, 0)  # Initialize biases to 0
    elif isinstance(m, nn.BatchNorm3d):
        nn.init.constant_(m.weight, 1)  # Initialize batchnorm weights to 1
        nn.init.constant_(m.bias, 0)  # Initialize batchnorm biases to 0

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass


#以像素点为序列
class Conv3LL(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv3LL, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       # nn.Dropout3d(p=0.2)

                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 3, 1, 1),
                                   nn.BatchNorm3d(out_size),
                                   nn.ReLU(inplace=True),
                                   # nn.Dropout3d(p=0.2)
                                   )
        self.maxv1 = nn.MaxPool3d(2)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        # print(outputs.shape)
        outputs = self.maxv1(outputs)
        return outputs

class Conv3DBlock(nn.Module):
    def __init__(self):
        super(Conv3DBlock, self).__init__()

        self.conv3LL0 = Conv3LL(1,16)
        self.conv3LL1 = Conv3LL(16,32)
        self.conv3LL2 = Conv3LL(32,64)
        self.conv3LL3 = Conv3LL(64,128)

    def forward(self, x):

        #以像素点为序列
        x = self.conv3LL0(x)
        x = self.conv3LL1(x)
        x = self.conv3LL2(x)
        x = self.conv3LL3(x)

        # return x,x1,x2
        return x

class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            # d_state="auto", # 20240109
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_model # 20240109
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D, N)

        # self.selective_scan = selective_scan_fn
        self.forward_core = self.forward_corev0

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    # an alternative to forward_corev1
    def forward_corev1(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))  # (b, d, h, w)
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

# x = torch.randn(20, 4*64, 4*64,96).to("cuda")
# net = SS2D(96).to("cuda")
# print(net(x).shape)

class SS_Conv_SSM(nn.Module):
    def __init__(
            self,
            hidden_dim: int,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)
        # self.finalconv11 = nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=1, stride=1)

    def forward(self, input: torch.Tensor):
        B, C,  H, W = input.size()

        # input = input.squeeze(2)

        input = input.view(B,C,H,W)
        x0 = input
        input = input.permute(0, 2, 3, 1).contiguous()
        x = self.drop_path(self.self_attention(self.ln_1(input)))
        x = x.permute(0, 3, 1, 2).contiguous()


        output =x+x0
        return output

class CrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=8):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads  # 多头注意力的头数
        self.query_dim = query_dim  # 查询（Query）向量的维度
        self.key_dim = key_dim      # 键（Key）向量的维度
        self.value_dim = value_dim  # 值（Value）向量的维度

        # 对查询、键、值分别进行线性变换，映射到对应的维度
        self.query_proj = nn.Linear(128, query_dim)  # 输入维度256，输出query_dim
        self.key_proj = nn.Linear(78, key_dim)       # 输入维度34，输出key_dim
        self.value_proj = nn.Linear(78, value_dim)   # 输入维度34，输出value_dim

        # 输出投影
        self.out_proj = nn.Linear(value_dim, value_dim)

        # 缩放因子，用于计算点积注意力的规模
        self.scale = torch.sqrt(torch.FloatTensor([key_dim])).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    def forward(self, query, key, value, mask=None):
        """
        query: 查询张量，形状为 (batch_size, num_queries, query_dim)
        key: 键张量，形状为 (batch_size, num_keys, key_dim)
        value: 值张量，形状为 (batch_size, num_values, value_dim)
        mask: 可选的遮罩张量，形状为 (batch_size, num_keys)，0 表示填充的token
        """
        # 对查询、键、值进行线性变换
        query = self.query_proj(query)  # (batch_size, num_queries, query_dim)
        key = self.key_proj(key)        # (batch_size, num_keys, key_dim)
        value = self.value_proj(value)  # (batch_size, num_values, value_dim)
        # 将查询、键、值张量分成多个头（multi-head）
        query1 = query
        query1 = torch.unsqueeze(query1, 1)

        value1 = value
        value1 = torch.unsqueeze(value1, 1)

        # 将查询、键、值张量分成多个头（multi-head）
        query1 =query
        query1 = torch.unsqueeze(query1, 1)
        batch_size = query.size(0)
        query = query.view(batch_size, -1, self.num_heads, self.query_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_queries, head_dim)
        key = key.view(batch_size, -1, self.num_heads, self.key_dim // self.num_heads).transpose(1, 2)        # (batch_size, num_heads, num_keys, head_dim)
        value = value.view(batch_size, -1, self.num_heads, self.value_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_values, head_dim)

        # 计算缩放的点积注意力分数
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # (batch_size, num_heads, num_queries, num_keys)

        # 如果提供了mask，则将其应用于注意力分数，防止模型关注到填充的token
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # 使用softmax函数归一化注意力分数
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, num_heads, num_queries, num_keys)

        # 根据注意力分数加权求和，得到上下文向量
        context = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_queries, head_dim)

        # 将多个头的输出拼接起来，然后通过输出投影得到最终结果
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * (self.value_dim // self.num_heads))  # (batch_size, num_queries, num_heads * head_dim)
        output = self.out_proj(context)  # (batch_size, num_queries, value_dim)
        # print(output.shape)
        # print(query1.shape)

        return output + query1  # 返回加上查询向量的结果





class CrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=8):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads  # 多头注意力的头数
        self.query_dim = query_dim  # 查询（Query）向量的维度
        self.key_dim = key_dim      # 键（Key）向量的维度
        self.value_dim = value_dim  # 值（Value）向量的维度

        # 对查询、键、值分别进行线性变换，映射到对应的维度
        self.query_proj = nn.Linear(128, query_dim)  # 输入维度256，输出query_dim
        self.key_proj = nn.Linear(78, key_dim)       # 输入维度34，输出key_dim
        self.value_proj = nn.Linear(78, value_dim)   # 输入维度34，输出value_dim

        # 输出投影
        self.out_proj = nn.Linear(value_dim, value_dim)

        # 缩放因子，用于计算点积注意力的规模
        self.scale = torch.sqrt(torch.FloatTensor([key_dim])).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    def forward(self, query, key, value, mask=None):
        """
        query: 查询张量，形状为 (batch_size, num_queries, query_dim)
        key: 键张量，形状为 (batch_size, num_keys, key_dim)
        value: 值张量，形状为 (batch_size, num_values, value_dim)
        mask: 可选的遮罩张量，形状为 (batch_size, num_keys)，0 表示填充的token
        """
        # 对查询、键、值进行线性变换
        query = self.query_proj(query)  # (batch_size, num_queries, query_dim)
        key = self.key_proj(key)        # (batch_size, num_keys, key_dim)
        value = self.value_proj(value)  # (batch_size, num_values, value_dim)

        # 将查询、键、值张量分成多个头（multi-head）
        query1 =query
        query1 = torch.unsqueeze(query1, 1)
        batch_size = query.size(0)
        query = query.view(batch_size, -1, self.num_heads, self.query_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_queries, head_dim)
        key = key.view(batch_size, -1, self.num_heads, self.key_dim // self.num_heads).transpose(1, 2)        # (batch_size, num_heads, num_keys, head_dim)
        value = value.view(batch_size, -1, self.num_heads, self.value_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_values, head_dim)

        # 计算缩放的点积注意力分数
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # (batch_size, num_heads, num_queries, num_keys)

        # 如果提供了mask，则将其应用于注意力分数，防止模型关注到填充的token
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # 使用softmax函数归一化注意力分数
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, num_heads, num_queries, num_keys)

        # 根据注意力分数加权求和，得到上下文向量
        context = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_queries, head_dim)

        # 将多个头的输出拼接起来，然后通过输出投影得到最终结果
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * (self.value_dim // self.num_heads))  # (batch_size, num_queries, num_heads * head_dim)
        output = self.out_proj(context)  # (batch_size, num_queries, value_dim)
        # print(output.shape)
        # print(query1.shape)

        return output + query1  # 返回加上查询向量的结果


class CrossAttention0(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=8):
        super(CrossAttention0, self).__init__()
        self.num_heads = num_heads  # 多头注意力的头数
        self.query_dim = query_dim  # 查询（Query）向量的维度
        self.key_dim = key_dim      # 键（Key）向量的维度
        self.value_dim = value_dim  # 值（Value）向量的维度

        # 对查询、键、值分别进行线性变换，映射到对应的维度
        self.query_proj = nn.Linear(78, query_dim)  # 输入维度256，输出query_dim
        self.key_proj = nn.Linear(128, key_dim)       # 输入维度34，输出key_dim
        self.value_proj = nn.Linear(128, value_dim)   # 输入维度34，输出value_dim

        # 输出投影
        self.out_proj = nn.Linear(value_dim, value_dim)

        # 缩放因子，用于计算点积注意力的规模
        self.scale = torch.sqrt(torch.FloatTensor([key_dim])).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    def forward(self, query, key, value, mask=None):
        """
        query: 查询张量，形状为 (batch_size, num_queries, query_dim)
        key: 键张量，形状为 (batch_size, num_keys, key_dim)
        value: 值张量，形状为 (batch_size, num_values, value_dim)
        mask: 可选的遮罩张量，形状为 (batch_size, num_keys)，0 表示填充的token
        """
        # 对查询、键、值进行线性变换
        query = self.query_proj(query)  # (batch_size, num_queries, query_dim)
        key = self.key_proj(key)        # (batch_size, num_keys, key_dim)
        value = self.value_proj(value)  # (batch_size, num_values, value_dim)
        # 将查询、键、值张量分成多个头（multi-head）
        query1 = query
        query1 = torch.unsqueeze(query1, 1)

        value1 = value
        value1 = torch.unsqueeze(value1, 1)

        # 将查询、键、值张量分成多个头（multi-head）
        query1 =query
        query1 = torch.unsqueeze(query1, 1)
        batch_size = query.size(0)
        query = query.view(batch_size, -1, self.num_heads, self.query_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_queries, head_dim)
        key = key.view(batch_size, -1, self.num_heads, self.key_dim // self.num_heads).transpose(1, 2)        # (batch_size, num_heads, num_keys, head_dim)
        value = value.view(batch_size, -1, self.num_heads, self.value_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_values, head_dim)

        # 计算缩放的点积注意力分数
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # (batch_size, num_heads, num_queries, num_keys)

        # 如果提供了mask，则将其应用于注意力分数，防止模型关注到填充的token
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # 使用softmax函数归一化注意力分数
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, num_heads, num_queries, num_keys)

        # 根据注意力分数加权求和，得到上下文向量
        context = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_queries, head_dim)

        # 将多个头的输出拼接起来，然后通过输出投影得到最终结果
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * (self.value_dim // self.num_heads))  # (batch_size, num_queries, num_heads * head_dim)
        output = self.out_proj(context)  # (batch_size, num_queries, value_dim)
        # print(output.shape)
        # print(query1.shape)

        return output + query1  # 返回加上查询向量的结果

def process_slices(x, ssm):
    """
    对输入张量 x 按照 D 维度逐平面处理，应用 SSM 操作。

    参数:
    x (Tensor): 输入张量，形状为 [B, C, D, H, W]
    ssm (nn.Module): 一个处理每个平面的操作，通常是一个卷积操作或其他自定义操作

    返回:
    Tensor: 处理后的输出张量，形状与输入相同
    """
    B, C, D, H, W = x.size()

    # 初始化输出张量，将其放到与输入 x 相同的设备上
    output_tensor = torch.zeros(B, C, D, H, W, device=x.device)

    for i in range(D):
        # 提取当前第 i 个平面
        slice_input = x[:, :, i, :, :]

        # 执行 SSM 操作
        processed_slice = ssm(slice_input)

        # 将处理后的结果赋值回输出张量
        output_tensor[:, :, i, :, :] = processed_slice

    return output_tensor


def Simi_cal(ele_fea):
    gamma_ = 1
    batch_size = ele_fea.shape[0]  # 获取批次大小
    num_ele = ele_fea.shape[1]  # 获取每个批次中的元素数量

    # 计算gamma值
    gamma = gamma_ / (torch.sum(torch.pow(torch.sum(ele_fea, dim=2), 2), dim=1) / num_ele)

    # 初始化相似度矩阵
    simi_mat_list = []

    # 对每个批次计算相似度矩阵
    for i in range(batch_size):
        simi_mat = torch.exp(-gamma[i] * torch.pow(torch.cdist(ele_fea[i], ele_fea[i], p=2), 2))
        simi_mat_list.append(simi_mat)

    # 将所有批次的相似度矩阵堆叠成一个新的张量
    return torch.stack(simi_mat_list, dim=0)

class WeightedSum(nn.Module):
    def __init__(self):
        super(WeightedSum, self).__init__()
        # 定义一个可训练的标量权重张量 w，形状为 (1)，它将用于加权
        self.weight = nn.Parameter(torch.randn(1))  # 权重是一个标量，初始值为随机数

    def forward(self, x1, xs):
        # 对权重进行 softmax 归一化
        # 注意这里的 softmax 应该在特定的维度上进行归一化，比如你可以在 batch 或空间维度上进行归一化
        weight = F.softmax(self.weight, dim=0)  # 这里我们将权重 softmax 归一化，在第 0 维上计算 softmax

        # 使用 softmax 后的权重进行加权求和
        output = weight * x1 + (1 - weight) * xs
        return output


class VSS(nn.Module):

    def __init__(self,
                 num_classes):
        super().__init__()

        self.conv3d_block = Conv3DBlock()

        self.conv3LL0 = Conv3LL(1, 16)
        self.conv3LL1 = Conv3LL(16, 32)
        self.conv3LL2 = Conv3LL(32, 64)
        self.conv3LL3 = Conv3LL(64, 128)

        self.ssm1 = SS_Conv_SSM(32)
        self.ssm2 = SS_Conv_SSM(64)
        self.ssm3 = SS_Conv_SSM(128)

        self.onehot = nn.Linear(71, 71)
        self.num = nn.Linear(7, 7)
        self.cross_attention = CrossAttention(128, 128, 128)
        self.cross_attention0 = CrossAttention0(64, 64, 64)
        self.classs = nn.Linear(128*9, 128)
        self.fc1 = nn.Linear(128 * 9, 512)  # 第一层，1200 -> 512
        self.fc2 = nn.Linear(512, 256)  # 第二层，512 -> 256
        self.fc3 = nn.Linear(256, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.cls = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.apply(kaiming_init)
        self.oh_conv1d = torch.nn.Conv1d(71, 30, kernel_size=1, stride=1)
        self.avg_pool1d = torch.nn.AvgPool1d(kernel_size=1)
        self.oh_batch_norm = torch.nn.BatchNorm1d(30)
        self.num_conv1d = torch.nn.Conv1d(7, 3, kernel_size=1, stride=1)
        self.num_batch_norm = torch.nn.BatchNorm1d(3)
        self.encoder_relu = torch.nn.ReLU()
        self.weit =WeightedSum()

        def process_slices(x, ssm):
            """
            对输入张量 x 按照 D 维度逐平面处理，应用 SSM 操作。

            参数:
            x (Tensor): 输入张量，形状为 [B, C, D, H, W]
            ssm (nn.Module): 一个处理每个平面的操作，通常是一个卷积操作或其他自定义操作

            返回:
            Tensor: 处理后的输出张量，形状与输入相同
            """
            B, C, D, H, W = x.size()

            # 初始化输出张量，将其放到与输入 x 相同的设备上
            output_tensor = torch.zeros(B, C, D, H, W, device=x.device)

            for i in range(D):
                # 提取当前第 i 个平面
                slice_input = x[:, :, i, :, :]

                # 执行 SSM 操作
                processed_slice = ssm(slice_input)

                # 将处理后的结果赋值回输出张量
                output_tensor[:, :, i, :, :] = processed_slice

            return output_tensor


    def forward(self, x,oneHot,num):
        x=x.squeeze(1)
        B, C, D, H, W = x.size()
        # x = self.conv3d_block(x)

        # x1=x
        # x2=x

        x = self.conv3LL0(x)
        x = self.conv3LL1(x)
        x = self.conv3LL2(x)

        # x1 = x
        # x2 = x


        B, C, D, H, W = x.size()
        xs =x
        xs=xs.permute(0,2,3,4,1)
        xs = xs.contiguous().view(B, -1, C)
        # print(xs.shape)
        xss = Simi_cal(xs)
        xs = torch.bmm(xss, xs)
        xs = xs.view(B, D, H, W, C)
        xs = xs.permute(0, 4, 1, 2, 3)

        x = self.weit(xs, x)

        x1 = x
        x2 = x

        # x = process_slices(x, self.ssm1)
        # x = self.conv3LL2(x)
        x =process_slices(x, self.ssm2)
        x = self.conv3LL3(x)
        x =process_slices(x, self.ssm3)

        x1=x1.permute(0,1,3,2,4)
        # x1 = self.conv3LL0(x1)
        # x1 = self.conv3LL1(x1)
        # x1 = self.conv3LL2(x1)



        # B, C, D, H, W = x1.size()
        # x1s =x1
        # x1s = x1s.permute(0, 2, 3, 4, 1)
        # x1s = x1s.contiguous().view(B, -1, C)
        # x1ss = Simi_cal(x1s)
        # x1s = torch.bmm(x1ss, x1s)
        # x1s = x1s.view(B, D, H, W, C)
        # x1s = x1s.permute(0, 4, 1, 2, 3)
        #
        # x1 =self.weit(x1s,x1)
        #
        # x1 = process_slices(x1, self.ssm1)
        # x1 = self.conv3LL2(x1)
        x1 = process_slices(x1, self.ssm2)
        x1 = self.conv3LL3(x1)
        x1 = process_slices(x1, self.ssm3)

        x2 = x2.permute(0, 1, 4, 2, 3)
        # x2 = self.conv3LL0(x2)
        # x2 = self.conv3LL1(x2)
        # x2 = self.conv3LL2(x2)
        #
        # B, C, D, H, W = x2.size()
        # x2s =x2
        # x2s = x2s.permute(0, 2, 3, 4, 1)
        # x2s= x2s.contiguous().view(B, -1, C)
        # x2ss = Simi_cal(x2s)
        # x2s = torch.bmm(x2ss, x2s)
        # x2s = x2s.view(B, D, H, W, C)
        # x2s = x2s.permute(0, 4, 1, 2, 3)
        #
        # x2 = self.weit(x2s, x2)
        #
        # x2 = process_slices(x2, self.ssm1)
        # x2 = self.conv3LL2(x2)
        x2 = process_slices(x2, self.ssm2)
        x2 = self.conv3LL3(x2)
        x2 = process_slices(x2, self.ssm3)






        # x = self.conv3d_block2(x)

        # x = self.conv3d_block5(x)

        # x = self.ssm1(x)
        # x =x.unsqueeze(2)
        # x =self.ssm1(x)
        # x = x.unsqueeze(2)
        # x =self.ssm1(x)
        # x = x.unsqueeze(2)
        # x = self.ssm1(x)
        # x = x.unsqueeze(2)
        # x = self.ssm1(x)
        # print(x.shape)
        # print(x1.shape)
        # print(x2.shape)
        x = x.view(x.shape[0], x.shape[1],-1)
        x = x.permute(0, 2, 1)
        # x = self.fc1(x)
        # x = self.relu(x)
        # x = self.fc2(x)
        # x = self.relu(x)
        # x = self.fc3(x)
        x1 = x1.view(x1.shape[0],x1.shape[1], -1)
        x1 = x1.permute(0, 2, 1)
        x2 = x2.view(x2.shape[0],x2.shape[1] ,-1)
        x2 = x2.permute(0, 2, 1)
        logits=torch.cat((x,x1, x2), 1)

        # oneHot = oneHot.to(torch.float32)
        # num = num.to(torch.float32)
        #
        # oneHot = self.onehot(oneHot)
        # oneHot =nn.functional.normalize(oneHot, dim=-1)
        #
        # num = self.num(num)
        # num = nn.functional.normalize(num, dim=-1)
        #
        # onenum = torch.cat([oneHot, num], 1).float()
        #
        # logits = self.cross_attention(x,onenum,onenum)
        # logits0=self.cross_attention0(onenum, x,x)
        # logits = torch.reshape(logits, [logits.shape[0], -1])
        # logits0 = torch.reshape(logits0, [logits0.shape[0], -1])
        # logits = torch.cat([logits, logits0], 1)
        return logits,x,x1,x2

        # return conv
# x = torch.randn(20,1, 1,27,50, 50).to("cuda")
# t = torch.randn(20, 71).to("cuda")
# z = torch.randn(20, 7).to("cuda")
# net = VSS(2).to("cuda")
# x,x1,x2,x3=net(x,t,z)
# print(x1.shape)


