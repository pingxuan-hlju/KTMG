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


class Conv3DLayer(nn.Module):
    def __init__(self):
        super(Conv3DLayer, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(3, 16, [3, 3, 1], 1, [1, 1, 0]),
                                  nn.BatchNorm3d(16),
                                  nn.ReLU(inplace=True),
                                  )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv2 = nn.Sequential(nn.Conv3d(16, 32, [3, 3, 1], 1, [1, 1, 0]),
                                  nn.BatchNorm3d(32),
                                  nn.ReLU(inplace=True),
                                  )
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv3 = nn.Sequential(nn.Conv3d(32, 64, [3, 3, 1], 1, [1, 1, 0]),
                                  nn.BatchNorm3d(64),
                                  nn.ReLU(inplace=True),
                                  )
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv4 = nn.Sequential(nn.Conv3d(64, 128, [3, 3, 1], 1, [1, 1, 0]),
                                  nn.BatchNorm3d(128),
                                  nn.ReLU(inplace=True),
                                  )
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))


    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.conv3(x)
        x = self.maxpool3(x)
        x = self.conv4(x)
        x = self.maxpool4(x)
        return x


class Conv3DLayer1(nn.Module):
    def __init__(self):
        super(Conv3DLayer1, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(3, 16, [3,3,1], 1, [1,1,0]),
                                   nn.BatchNorm3d(16),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(1, 2, 2))
        self.conv2 = nn.Sequential(nn.Conv3d(16, 16, [1, 3, 3], [2,1,1], [2, 1, 1]),
                                   nn.BatchNorm3d(16),
                                   nn.ReLU(inplace=True),
                                   )

    def forward(self, x):
        x=self.conv1(x)
        x=self.maxpool1(x)
        x=self.conv2(x)
        return x

# x = torch.randn(20, 1,27,200, 200).to("cuda")
# net = Conv3DLayer1().to("cuda")
# print(net(x).shape)

class Conv3DLayer2(nn.Module):
    def __init__(self):
        super(Conv3DLayer2, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(16, 32, [3,3,1], 1, [1,1,0]),
                                   nn.BatchNorm3d(32),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        # self.conv2 = nn.Sequential(nn.Conv3d(16, 16, [1, 3, 3], [2,1,1], [1, 1, 1]),
        #                            nn.BatchNorm3d(16),
        #                            nn.ReLU(inplace=True),
        self.conv2 = nn.Sequential(nn.Conv3d(32, 32, [3, 3, 1], 1, [1, 1, 0]),
                                   nn.BatchNorm3d(32),
                                   nn.ReLU(inplace=True),
                                   )
        #                            )
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 1, 1))

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        return x
# x = torch.randn(20, 9,16,100, 100).to("cuda")
# net = Conv3DLayer2().to("cuda")
# print(net(x).shape)

class Conv3DLayer3(nn.Module):
    def __init__(self):
        super(Conv3DLayer3, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(32, 64, [3,3,1], 1, [1,1,0]),
                                   nn.BatchNorm3d(64),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        # self.conv2 = nn.Sequential(nn.Conv3d(64, 64, [3, 3, 3], [2,1,1], [0, 1, 1]),
        #                            nn.BatchNorm3d(64),
        #                            nn.ReLU(inplace=True),
        #                            )
        self.conv2 = nn.Sequential(nn.Conv3d(64, 64, [3, 3, 1], 1, [1, 1, 0]),
                                   nn.BatchNorm3d(64),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        return x
# x = torch.randn(20, 27,9,50, 50).to("cuda")
# net = Conv3DLayer3().to("cuda")
# print(net(x).shape)

class Conv3DLayer4(nn.Module):
    def __init__(self):
        super(Conv3DLayer4, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(64, 128, [3,3,1], 1, [1,1,0]),
                                   nn.BatchNorm3d(128),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(1, 2, 2))
        self.conv2 = nn.Sequential(nn.Conv3d(128, 128, [3, 3, 3], [2,1,1], [0, 1, 1]),
                                   nn.BatchNorm3d(128),
                                   nn.ReLU(inplace=True),
                                   )

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        return x
# x = torch.randn(20, 81,4,25, 25).to("cuda")
# net = Conv3DLayer4().to("cuda")
# print(net(x).shape)

class Conv3DLayer5(nn.Module):
    def __init__(self):
        super(Conv3DLayer5, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(243, 243, [3,3,1], 1, [1,1,0]),
                                   nn.BatchNorm3d(243),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(1, 2, 2))
        self.conv2 = nn.Sequential(nn.Conv3d(243, 243, [3, 3, 1], 1, [1, 1, 0]),
                                   nn.BatchNorm3d(243),
                                   nn.ReLU(inplace=True),
                                   )
        self.maxpool2 = nn.MaxPool3d(kernel_size=(1, 2, 2))

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        # x = self.conv2(x)
        # x = self.maxpool2(x)
        return x
# x = torch.randn(20, 243,1,12, 12).to("cuda")
# net = Conv3DLayer5().to("cuda")
# print(net(x).shape)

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
        x0=input
        B, C, D, H, W = input.size()
        total_elements = D * H * W

        # 计算新的 H1, W1
        H1 = int(math.sqrt(total_elements))
        input = input.view(B, C, D*H*W)
        input = input.view(B,C,H1,H1)
        input = input.permute(0, 2, 3, 1).contiguous()
        x = self.drop_path(self.self_attention(self.ln_1(input)))
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(B, C, D, H, W)


        output =x+x0
        return output


class CrossModalAttention(nn.Module):
    def __init__(self, image_feature_dim, text_feature_dim, attention_dim):
        super(CrossModalAttention, self).__init__()

        # 图像特征到注意力空间的映射
        self.image_to_attention = nn.Linear(image_feature_dim, attention_dim)

        # 文本特征到注意力空间的映射
        self.text_to_attention = nn.Linear(text_feature_dim, attention_dim)

        # # 用于生成最终跨模态加权特征的线性层
        # self.fusion_layer = nn.Linear(attention_dim, 1)

    def forward(self, image_features, text_features):
        # 图像特征和文本特征投影到相同的注意力空间
        image_attention_scores = self.image_to_attention(image_features)  # (batch_size, attention_dim)
        text_attention_scores = self.text_to_attention(text_features)  # (batch_size, attention_dim)

        # 计算注意力权重，使用点积注意力
        attention_weights = torch.matmul(image_attention_scores, text_attention_scores.T)  # (batch_size, batch_size)

        # 归一化注意力权重
        attention_weights = F.softmax(attention_weights, dim=-1)  # (batch_size, batch_size)

        # 将注意力权重应用到图像和文本特征上
        image_weighted_features = torch.matmul(attention_weights, text_features)  # (batch_size, text_feature_dim)
        # print(image_weighted_features.shape)

        # 融合加权后的图像特征和文本特征
        fused_features = image_weighted_features + image_attention_scores  # (batch_size, image_feature_dim)

        # # 使用fusion_layer生成最终的融合特征
        # fusion_output = self.fusion_layer(fused_features)  # (batch_size, 1)

        return fused_features

class CrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=8):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads  # 多头注意力的头数
        self.query_dim = query_dim  # 查询（Query）向量的维度
        self.key_dim = key_dim      # 键（Key）向量的维度
        self.value_dim = value_dim  # 值（Value）向量的维度

        # 对查询、键、值分别进行线性变换，映射到对应的维度
        self.query_proj = nn.Linear(64, query_dim)
        self.key_proj = nn.Linear(78, key_dim)
        self.value_proj = nn.Linear(78, value_dim)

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

        # # 将查询、键、值张量分成多个头（multi-head）
        # query = query.view(query.size(0), query.size(1), self.num_heads, -1).transpose(1, 2)  # (batch_size, num_heads, num_queries, head_dim)
        # key = key.view(key.size(0), key.size(1), self.num_heads, -1).transpose(1, 2)        # (batch_size, num_heads, num_keys, head_dim)
        # value = value.view(value.size(0), value.size(1), self.num_heads, -1).transpose(1, 2)  # (batch_size, num_heads, num_values, head_dim)

        # 计算缩放的点积注意力分数
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # (batch_size, num_heads, num_queries, num_keys)
        # print(attention_scores.shape)

        # 如果提供了mask，则将其应用于注意力分数，防止模型关注到填充的token
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # 使用softmax函数归一化注意力分数
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, num_heads, num_queries, num_keys)

        # 根据注意力分数加权求和，得到上下文向量
        context = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_queries, head_dim)

        # 将多个头的输出拼接起来，然后通过输出投影得到最终结果
        context = context.transpose(1, 2).contiguous().view(query.size(0), query.size(1), -1)  # (batch_size, num_queries, num_heads * head_dim)
        output = self.out_proj(context)  # (batch_size, num_queries, value_dim)

        return output + query

class VSS(nn.Module):

    def __init__(self,
                 num_classes):
        super().__init__()
        self.conv   = Conv3DLayer()
        self.conv_1 = Conv3DLayer1()
        self.conv_2 = Conv3DLayer2()
        self.conv_3 = Conv3DLayer3()
        self.conv_4 = Conv3DLayer4()
        # self.conv_5 = Conv3DLayer5()

        self.ssm1 = SS_Conv_SSM(16)
        self.ssm2 = SS_Conv_SSM(32)
        self.ssm3 = SS_Conv_SSM(64)
        self.ssm4 = SS_Conv_SSM(128)


        self.cls0 = nn.Linear(768,128)
        self.cls = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

        self.apply(kaiming_init)

        self.oh_conv1d = torch.nn.Conv1d(71, 30, kernel_size=1, stride=1)
        # self.maxpool1d = torch.nn.MaxPool1d(kernel_size=1)
        self.avg_pool1d = torch.nn.AvgPool1d(kernel_size=1)
        self.oh_batch_norm = torch.nn.BatchNorm1d(30)

        self.num_conv1d = torch.nn.Conv1d(7, 3, kernel_size=1, stride=1)
        self.num_batch_norm = torch.nn.BatchNorm1d(3)

        self.encoder_relu = torch.nn.ReLU()

        self.conv_cmsa = torch.nn.Conv3d(in_channels=161, out_channels=161, kernel_size=1)

        self.maxpool_cmsa = torch.nn.MaxPool3d(kernel_size=2, stride=2, padding=[1, 0, 0])  # 1,0,0

        self.conv_cmsa2 = torch.nn.Conv3d(in_channels=161, out_channels=int(161 / 2), kernel_size=1)

        self.final_conv_cmsa = torch.nn.Conv3d(in_channels=161, out_channels=161, kernel_size=1)

        self.relu_cmsa = torch.nn.ReLU()

        self.softmax_cmsa = torch.nn.Softmax()

        self.softmax_cmsa2 = torch.nn.Softmax(dim=-1)

        self.classifier = nn.Linear(194, num_classes)

        self.classifier1 = nn.Linear(156, num_classes)

        self.attention = CrossModalAttention(243,78,78)

        self.onehotnum = nn.Linear(78,39)

        self.convv = nn.Linear(128*9,39)

        self.croosatteion = CrossAttention(32,32,32)

        self.classout = nn.Linear(9*32+39,2)
        self.classoutput = nn.Linear(256,2)



    def aggregation_concat(self, *attended_maps):  # ok

            return self.classifier(torch.cat(attended_maps, dim=1))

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


    def CMSA_layer(self, in_feats, dim, conv, maxpool, final_conv, relu_cmsa, softmax_cmsa):

        # query
        query = conv(in_feats) #[10,161,1,3,3]
        query = relu_cmsa(query)  # [10, 64, 3, 6, 6]
        query = torch.reshape(query, [in_feats.shape[0], dim, -1])  # [10, 161, 9]
        query = torch.transpose(query, 2, 1)  # [10, 9, 161] instead of transposing key, i transposed query
        # print("after transpose query:", query.shape)

        # key
        key = conv(in_feats)  # [10, 161, 1, 3, 3]
        #   print("key after conv:", key.shape)
        key = relu_cmsa(key)

        #key = maxpool(key)  # [10, 64, 1, 1, 1]

        #   print("key after maxpool: ", key.shape)

        key = torch.reshape(key, [in_feats.shape[0], dim, -1])  # [10, 161, 1]
        #    print("key after reshape", key.shape)

        # key = torch.transpose(key,2,1)
        # print("after transpose", key.shape)

        # first multiplication: query X key
        # QUERY X KEY -> SOFTMAX
        queryXkey = torch.matmul(query, key)  # [10, 9, 1]
        # print("query x key = ", queryXkey.shape)
        #queryXkey1 = self.softmax_cmsa1(queryXkey)  # [10, 9, 1]
        #queryXkey2 = self.softmax_cmsa2(queryXkey)
        queryXkey = self.softmax_cmsa2(queryXkey)
        # print("after softmax:", queryXkey.shape)

        # value
        value = conv(in_feats)  # [10, 64, 1, 1, 1]
        # print("value", value.shape)
        value = relu_cmsa(value)
        #value = maxpool(value)  #
        # print("value maxpool", value.shape)

        value = torch.reshape(value, [in_feats.shape[0], dim, -1])  # [10, 161, 1]
        # print("value after reshape", value.shape)

        value = torch.transpose(value, 2, 1)  # [10, 18, 64]
        # print("value after transpose", value.shape)

        # VALUE X (QUERY X KEY)
        final_fea = torch.matmul(queryXkey, value)  # [10, 108, 64]
        # print("final shape", final_fea.shape)
        final_fea = torch.transpose(final_fea,2,1) #[10,161,9]
        final_fea = torch.reshape(final_fea, [in_feats.shape[0], dim, -1, in_feats.shape[3],
                                              in_feats.shape[4]])  # [10, 64, 3, 6, 6]
        # print("final 5 dimension tensor", final_fea.shape)

        # last conv layer
        final_fea = final_conv(final_fea)  # [10, 128, 3, 6, 6]
        final_fea = relu_cmsa(final_fea)
        final_fea = final_fea + in_feats  # [10, 128, 3, 6, 6]
        # print(final_fea.shape)

        # avg pooling
        #final_fea = self.avgpool3d_cmsa(final_fea)
        # final_fea = torch.mean(final_fea, dim=2)  # [10, 128, 6, 6]
        # print("after avg pooling", final_fea.shape)

        return final_fea







    def forward(self, x,oneHot,num):
        # print(x.shape)


        x=x.squeeze(1)
        B, C, D, H, W = x.size()

        conv = self.conv(x)
        # print(x.shape)
        conv1 = self.conv_1(x)
        conv2 = self.ssm1(conv1)
        conv3 = self.conv_2(conv2)
        conv4 = self.ssm2(conv3)
        conv5 = self.conv_3(conv4)
        conv6 = self.ssm3(conv5)
        # conv7 = self.conv_4(conv6)
        # conv8 = self.ssm4(conv7)
        # conv9 = self.conv_5(conv8)

        # conv1 =self.conv_1(x)
        # conv2 =self.conv_2(conv1)
        # conv3 =self.conv_3(conv2)
        # conv4 =self.conv_4(conv3)

        # conv = torch.sum(conv8.view(B, conv8.shape[1], -1), dim=-1)


        conv6 = torch.reshape(conv6, [B, conv6.shape[1], -1])
        conv6 = conv6.permute(0, 2, 1)

        conv= torch.sum(conv.view(B,conv.shape[1] ,-1),dim=-1)
        # print(conv8.shape)
        # conv8 = torch.reshape(conv8, [B, -1])
        onenum = torch.cat([oneHot, num],1).float()
        onenum1= self.onehotnum(onenum)
        onenum = onenum.unsqueeze(-1)
        onenum = onenum.permute(0, 2, 1)
        # print(onenum.shape)
        output = self.croosatteion(conv6, onenum,onenum)
        # print(output.shape)
        # onenum = self.onehotnum(onenum)

        output = output.reshape(output.size(0), -1)
        # print(output.shape)
        output = torch.cat([output,onenum1],1)
        output = self.classout(output)
        # output = self.relu_cmsa(output)
        #
        # output = self.classoutput(output)







        # text = torch.cat([oneHot, num], 1)
        # text = text.type(torch.cuda.FloatTensor)  # .to('cuda')
        #
        # t_onehot = self.catnum_tensor(oneHot, self.oh_conv1d, self.oh_batch_norm, 71, 30, [1, 3, 3])
        # t_num = self.catnum_tensor(num, self.num_conv1d, self.num_batch_norm, 7, 3, [1, 3, 3])
        #
        # in_feat5 = torch.cat([conv8, t_onehot, t_num], 1)  # [b,207,1,3,3] # add t_onehot,
        # in_feat5 = in_feat5.type(torch.cuda.FloatTensor)  # .to('cuda')
        #
        #
        #
        # cmsa_gconv = self.CMSA_layer(in_feat5, dim=161, conv=self.conv_cmsa, maxpool=self.maxpool_cmsa,
        #                               final_conv=self.final_conv_cmsa, relu_cmsa=self.relu_cmsa,
        #                               softmax_cmsa=self.softmax_cmsa)
        #
        # # cross_atten = self.attention(conv, text)
        #
        # # cross_atten = torch.cat([cross_atten, text], 1)
        #
        # # pooled_view = self.classifier1(cross_atten)
        #
        # g1 = torch.sum(t_onehot.view(B, t_onehot.shape[1], -1), dim=-1)
        # g2 = torch.sum(t_num.view(B, t_num.shape[1], -1), dim=-1)
        # pooled_cmsa = torch.sum(cmsa_gconv.view(B, cmsa_gconv.shape[1], -1), dim=-1)

        # pooled_view = self.aggregation_concat(g1, g2, pooled_cmsa)


        #
        #
        #
        # conv = self.cls0(conv)
        # conv = self.relu(conv)
        #
        # conv = self.cls(conv)

        return output
        # return conv
# x = torch.randn(20,1, 1,27,50, 50).to("cuda")
# t = torch.randn(20, 71).to("cuda")
# z = torch.randn(20, 7).to("cuda")
# net = VSS(2).to("cuda")
# print(net(x,t,z).shape)

