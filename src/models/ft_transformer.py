"""FT-Transformer (Gorishniy, Rubachev, Khrulkov, Babenko, NeurIPS 2021, arXiv:2106.11959).
Feature tokenizer (x_i*W_i+b_i) + [CLS] token + pre-norm Transformer blocks (ReGLU FFN,
no norm before first block's attention) + head on [CLS]: LayerNorm-ReLU-Linear."""
import math, torch, torch.nn as nn, torch.nn.functional as F


class NumTokenizer(nn.Module):
    def __init__(self, n_features, d):
        super().__init__()
        self.w = nn.Parameter(torch.empty(n_features, d)); self.b = nn.Parameter(torch.empty(n_features, d))
        bound = 1 / math.sqrt(d)
        nn.init.uniform_(self.w, -bound, bound); nn.init.uniform_(self.b, -bound, bound)
        self.cls = nn.Parameter(torch.empty(1, 1, d)); nn.init.uniform_(self.cls, -bound, bound)

    def forward(self, x):
        t = x.unsqueeze(-1) * self.w + self.b                      # [B,F,d]
        return torch.cat([self.cls.expand(len(x), -1, -1), t], 1)  # [B,F+1,d]


class ReGLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, -1); return a * F.relu(b)


class Block(nn.Module):
    def __init__(self, d, heads, ffn_mult, attn_drop, ffn_drop, first, ffn=None):
        super().__init__()
        self.n1 = nn.Identity() if first else nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d); self.h = heads; self.ad = attn_drop
        self.n2 = nn.LayerNorm(d)
        self.ffn = ffn if ffn is not None else nn.Sequential(
            nn.Linear(d, int(d * ffn_mult) * 2), ReGLU(), nn.Dropout(ffn_drop), nn.Linear(int(d * ffn_mult), d))
        self.drop = nn.Dropout(ffn_drop); self.last_attn = None

    def forward(self, x, keep_attn=False):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if keep_attn:
            a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(D // self.h), -1)
            self.last_attn = a.detach(); y = a @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.ad if self.training else 0.0)
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ffn(self.n2(x)))


class FTTransformer(nn.Module):
    def __init__(self, n_features, n_classes, d=32, layers=2, heads=4, ffn_mult=4 / 3,
                 attn_drop=0.1, ffn_drop=0.1, resid_drop=0.0):
        super().__init__()
        self.tok = NumTokenizer(n_features, d)
        self.blocks = nn.ModuleList([Block(d, heads, ffn_mult, attn_drop, ffn_drop, first=(i == 0)) for i in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_classes))

    def forward(self, x, keep_attn=False):
        h = self.tok(x)
        for b in self.blocks: h = b(h, keep_attn)
        return self.head(h[:, 0])
