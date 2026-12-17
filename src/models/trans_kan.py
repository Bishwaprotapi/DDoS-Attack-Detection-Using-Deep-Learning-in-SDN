"""Trans-KAN: Transformer encoder whose position-wise FFNs and classifier are Kolmogorov-Arnold
layers. Follows the *design idea* of TFKAN (Fares et al., Egyptian Informatics J. 2025; KAN in
place of MLP inside the Transformer) and Transformer-KAN (Lu et al., Brodogradnja 2025).
Exact published hyper-parameters were not verified -> documented adaptation. KANLinear follows
Liu et al. 2024 (arXiv:2404.19756) with the B-spline basis of the 'efficient-kan' formulation."""
import torch, torch.nn as nn, torch.nn.functional as F
from .ft_transformer import NumTokenizer, Block


class KANLinear(nn.Module):
    def __init__(self, i, o, grid=5, order=3, lo=-3.0, hi=3.0):
        super().__init__()
        self.i, self.o, self.g, self.k = i, o, grid, order
        h = (hi - lo) / grid
        pts = torch.arange(-order, grid + order + 1) * h + lo
        self.register_buffer("grid", pts.expand(i, -1).contiguous())
        self.lo, self.hi = lo, hi
        self.base = nn.Parameter(torch.empty(o, i)); nn.init.kaiming_uniform_(self.base, a=5 ** 0.5)
        self.spline = nn.Parameter(torch.randn(o, i, grid + order) * 0.1)
        self.scaler = nn.Parameter(torch.empty(o, i)); nn.init.kaiming_uniform_(self.scaler, a=5 ** 0.5)

    def bsplines(self, x):                      # x [N,i] -> [N,i,g+k]
        x = x.clamp(self.lo, self.hi).unsqueeze(-1); g = self.grid
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.k + 1):
            b = (x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * b[..., :-1] + \
                (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[..., 1:]
        return b

    def forward(self, x):
        sh = x.shape; x = x.reshape(-1, self.i)
        base = F.linear(F.silu(x), self.base)
        sp = F.linear(self.bsplines(x).reshape(len(x), -1), (self.spline * self.scaler.unsqueeze(-1)).reshape(self.o, -1))
        return (base + sp).reshape(*sh[:-1], self.o)


class TransKAN(nn.Module):
    def __init__(self, n_features, n_classes, d=24, layers=2, heads=4, kan_hidden=32, grid=5, drop=0.1):
        super().__init__()
        self.tok = NumTokenizer(n_features, d)
        self.blocks = nn.ModuleList([
            Block(d, heads, 1, drop, drop, first=(i == 0),
                  ffn=nn.Sequential(KANLinear(d, kan_hidden, grid), nn.Dropout(drop), KANLinear(kan_hidden, d, grid)))
            for i in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(KANLinear(d, kan_hidden, grid), nn.LayerNorm(kan_hidden), KANLinear(kan_hidden, n_classes, grid))

    def forward(self, x):
        h = self.tok(x)
        for b in self.blocks: h = b(h)
        return self.head(self.norm(h[:, 0]))
