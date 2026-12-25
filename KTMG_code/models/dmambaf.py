import math
import torch
from torch import nn
from torch.nn import functional as F
from einops import repeat

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as cuda_scan
except (ImportError, OSError, RuntimeError):
    cuda_scan = None

def selective_scan_fn(u, delta, A, B, C, D, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False):
    if u.is_cuda and cuda_scan is not None:
        return cuda_scan(u,delta,A,B,C,D,z=z,delta_bias=delta_bias,
                         delta_softplus=delta_softplus,return_last_state=return_last_state)
    if delta_bias is not None:
        delta = delta + delta_bias[None,:,None]
    if delta_softplus:
        delta = F.softplus(delta)
    batch, channels, length = u.shape
    groups = B.shape[1]
    width = channels // groups
    state = A.shape[-1]
    u = u.reshape(batch,groups,width,length)
    delta = delta.reshape_as(u)
    A = A.reshape(groups,width,state)
    h = u.new_zeros(batch,groups,width,state)
    outputs = []
    for start in range(0,length,32):
        end = min(start+32,length)
        dt = delta[...,start:end]
        a = torch.exp(dt.unsqueeze(-2)*A[None,...,None])
        b = (dt*u[...,start:end]).unsqueeze(-2)*B[:,:,None,:,start:end]
        step = 1
        while step < end-start:
            b = torch.cat((b[...,:step], b[...,step:]+a[...,step:]*b[...,:-step]),-1)
            a = torch.cat((a[...,:step], a[...,step:]*a[...,:-step]),-1)
            step *= 2
        hseq = b+a*h.unsqueeze(-1)
        h = hseq[...,-1]
        outputs.append((hseq*C[:,:,None,:,start:end]).sum(-2))
    y = torch.cat(outputs,-1).reshape(batch,channels,length)
    y = y + D[None,:,None]*u.reshape(batch,channels,length)
    if z is not None:
        y = y*F.silu(z)
    return (y,h.reshape(batch,channels,state)) if return_last_state else y

def init_weights(m, init_type='kaiming'):
    if isinstance(m, (nn.Conv3d,nn.Conv2d,nn.Linear)):
        nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m,nn.BatchNorm3d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

class Conv3LL(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv3LL, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),


                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 3, 1, 1),
                                   nn.BatchNorm3d(out_size),
                                   nn.ReLU(inplace=True),

                                   )
        self.maxv1 = nn.MaxPool3d(2)


        for m in self.modules():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):

        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)

        outputs = self.maxv1(outputs)
        return outputs

class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,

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
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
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
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)


        self.forward_core = self.forward_corev0

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)


        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError


        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)

        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):

        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):

        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)

        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)


        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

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


    def forward_corev1(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)

        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)


        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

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
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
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

class VSS(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv3LL0 = Conv3LL(1, 16)
        self.conv3LL1 = Conv3LL(16, 32)
        self.conv3LL2 = Conv3LL(32, 64)
        self.ssm2 = SS2D(d_model=64)
        self.pre_norm = nn.LayerNorm(64)
        self.dwconv = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.context_norm = nn.LayerNorm(64)
        self.mod_norm = nn.LayerNorm(64)
        self.alpha = nn.Parameter(torch.ones(()))

    def slice_features(self, volume):

        b,c,n,h,w = volume.shape
        slices = volume.permute(0,2,3,4,1).reshape(b*n,h,w,c)
        tokens = []
        for f in slices.split(4):
            y = self.dwconv(self.pre_norm(f).permute(0,3,1,2))
            psi = self.context_norm(self.ssm2(y.permute(0,2,3,1).contiguous()))
            tokens.append((f+self.alpha*self.mod_norm(f*psi)).amax(dim=(1,2)))
        return torch.cat(tokens,0).reshape(b,n,c)

    def forward(self, x, oneHot=None, num=None):
        if x.ndim == 6:
            x = x.squeeze(1)
        x0 = self.conv3LL2(self.conv3LL1(self.conv3LL0(x)))
        a = self.slice_features(x0)
        c = self.slice_features(x0.permute(0, 1, 3, 2, 4))
        s = self.slice_features(x0.permute(0, 1, 4, 2, 3))
        return torch.cat((a, c, s), dim=1), a, c, s, x0
