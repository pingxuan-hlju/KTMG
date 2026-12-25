import torch
from torch import nn
from models.dmambaf import VSS
from models.KAN import KAN

class SimpleAttention(nn.Module):
    def __init__(self, input_dim, output_dim, r=8, layers=1):
        super().__init__()
        if input_dim != output_dim:
            raise ValueError("KAN output must equal clinical attention dimension")
        self.d, self.r = output_dim, r
        self.query = nn.ModuleList(nn.Linear(input_dim, output_dim*r, bias=False) for _ in range(layers))
        self.key = nn.ModuleList(nn.Linear(input_dim, output_dim*r, bias=False) for _ in range(layers))
        self.value = nn.ModuleList(nn.Linear(input_dim, output_dim, bias=False) for _ in range(layers))
        self.beta = nn.Parameter(torch.ones(()))

    def forward(self, x):
        h = x
        for q,k,v in zip(self.query,self.key,self.value):
            Q = q(h).reshape(-1,self.d,self.r)
            K = k(h).reshape(-1,self.d,self.r)
            A = (Q @ K.transpose(-1,-2) / self.r**0.5).softmax(-1)
            h = (A @ v(h).unsqueeze(-1)).squeeze(-1)
        return h + self.beta*x

class ComplementarityAttention(nn.Module):
    def __init__(self, d=80, r=8):
        super().__init__()
        self.r = r
        self.U_ct = nn.Parameter(torch.empty(d,r))
        self.U_cli = nn.Parameter(torch.empty(d,r))
        nn.init.xavier_uniform_(self.U_ct)
        nn.init.xavier_uniform_(self.U_cli)
        self.alpha_ct = nn.Parameter(torch.ones(()))
        self.alpha_cli = nn.Parameter(torch.ones(()))
        self.fusion = nn.Linear(d*d,d,bias=False)

    def forward(self, Fi, Ft):
        M = ((Fi.unsqueeze(-1)*self.U_ct) @
             (Ft.unsqueeze(-1)*self.U_cli).transpose(-1,-2)) / self.r**0.5
        i = (M.softmax(-1) @ Ft.unsqueeze(-1)).squeeze(-1) + self.alpha_ct*Fi
        t = (M.transpose(-1,-2).softmax(-1) @ Fi.unsqueeze(-1)).squeeze(-1) + self.alpha_cli*Ft
        return self.fusion((i.unsqueeze(-1)*t.unsqueeze(-2)).flatten(1))

class SlicePlaneTransformer(nn.Module):
    def __init__(self, channels=64, pos_dim=8, plane_dim=8, heads=8, layers=1):
        super().__init__()
        self.d = channels + pos_dim + plane_dim
        self.pos = nn.Linear(1,pos_dim)
        self.plane = nn.Embedding(3,plane_dim)
        self.attn = nn.ModuleList(nn.MultiheadAttention(self.d,heads,batch_first=True) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(self.d) for _ in range(layers))

    def forward(self, planes, return_attention=False):
        seq = []
        for i,x in enumerate(planes):
            b,n,_ = x.shape
            pos = torch.linspace(0,1,n,device=x.device,dtype=x.dtype).view(1,n,1)
            pe = self.pos(pos).expand(b,-1,-1)
            e = self.plane.weight[i].view(1,1,-1).expand(b,n,-1)
            seq.append(torch.cat((x,pe,e),dim=-1))
        x = torch.cat(seq,dim=1)
        weights = []
        for attn,norm in zip(self.attn,self.norm):
            y,w = attn(x,x,x,need_weights=return_attention,average_attn_weights=False)
            x = norm(x+y)
            if return_attention:
                weights.append(w)
        pooled = x.amax(dim=1)
        return (pooled,weights) if return_attention else pooled

class M3T(nn.Module):
    def __init__(self, num_classes=2, cat_dim=64, num_dim=11, **kwargs):
        super().__init__()
        from models.grap import CategorySensitiveGCN
        self.cat_dim, self.num_dim = cat_dim, num_dim
        self.vss = VSS(num_classes)
        self.mulll = SlicePlaneTransformer()
        d, f = self.mulll.d, 64
        self.output_dim = d+f
        self.kan = KAN(layers_hidden=[cat_dim+num_dim,d,d])
        self.sim_attention = SimpleAttention(d,d)
        self.comattentioon = ComplementarityAttention(d)
        self.graph_pool = nn.AdaptiveAvgPool3d((3,6,6))
        self.ct_proj = nn.Linear(64,f,bias=False)
        self.cli_proj = nn.Linear(d,8*f)
        self.han = CategorySensitiveGCN(f=f)
        self.Wagg = nn.Parameter(torch.full((1,116),1/116))

    def forward(self, x, oneHot, num):
        if oneHot.shape[-1] != self.cat_dim or num.shape[-1] != self.num_dim:
            raise ValueError("Clinical feature dimensions do not match dataset configuration")
        _,a,c,s,x0 = self.vss(x,oneHot,num)
        kct = self.mulll((a,c,s))
        trel = self.kan(torch.cat((oneHot.float(),num.float()),dim=-1))
        tcli = self.sim_attention(trel)
        ct = self.ct_proj(self.graph_pool(x0).flatten(2).transpose(1,2))
        cli = self.cli_proj(tcli).reshape(x.shape[0],8,64)
        z = self.han(torch.cat((ct,cli),dim=1),ct.shape[1])
        zgra = (self.Wagg @ z).squeeze(1)
        phi = self.comattentioon(kct,tcli)
        return torch.cat((zgra,phi),dim=-1)
