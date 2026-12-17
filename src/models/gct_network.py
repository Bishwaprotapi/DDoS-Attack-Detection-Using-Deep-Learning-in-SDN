"""GCTNetwork (Kalafy, Pashazadeh, Salehpour, Sci. Rep. 16:2305, 2026, doi:10.1038/s41598-025-32102-x).
Reproduced from the paper's text: 2 stacked Gated Convolutional Temporal (GCT) layers jointly
transforming node+edge features (edge-conditioned attention over neighbours, gated update, ReLU),
an Edge-Aware LSTM graph layer (aggregated neighbour+edge messages -> LSTM state evolving over
consecutive graph snapshots), a Graph Attention layer using edge features, and an edge-level
classifier on [h_src||h_dst||e]. Pure-PyTorch scatter ops (no PyG). Paper dims (node 80, edge 37,
hidden 768, lr 1e-3, 100 epochs) are replaced by CPU-feasible values -> documented adaptation."""
import torch, torch.nn as nn, torch.nn.functional as F


def seg_softmax(score, idx, n):
    mx = torch.full((n,), -1e9).scatter_reduce(0, idx, score, "amax", include_self=True)
    e = torch.exp(score - mx[idx]); s = torch.zeros(n).index_add_(0, idx, e)
    return e / (s[idx] + 1e-9)


class GCTLayer(nn.Module):
    def __init__(self, nin, ein, h):
        super().__init__()
        self.pn, self.pe = nn.Linear(nin, h), nn.Linear(ein, h)
        self.att = nn.Linear(3 * h, 1); self.msg = nn.Linear(2 * h, h)
        self.gate = nn.Linear(2 * h, h); self.upd = nn.Linear(2 * h, h); self.eout = nn.Linear(3 * h, h)

    def forward(self, x, e, src, dst):
        n = len(x); hn, he = self.pn(x), self.pe(e)
        if len(src) == 0: return F.relu(hn), he
        a = seg_softmax(F.leaky_relu(self.att(torch.cat([hn[src], hn[dst], he], 1))).squeeze(-1), dst, n)
        m = torch.zeros(n, hn.shape[1]).index_add_(0, dst, a.unsqueeze(1) * self.msg(torch.cat([hn[src], he], 1)))
        g = torch.sigmoid(self.gate(torch.cat([hn, m], 1)))               # controlled update
        h = F.relu(g * torch.tanh(self.upd(torch.cat([hn, m], 1))) + (1 - g) * hn)
        return h, F.relu(self.eout(torch.cat([h[src], h[dst], he], 1)))


class EdgeAwareLSTM(nn.Module):
    def __init__(self, h):
        super().__init__(); self.m = nn.Linear(2 * h, h); self.cell = nn.LSTMCell(h, h); self.h = h

    def forward(self, x, e, src, dst, state):
        n = len(x); agg = torch.zeros(n, self.h)
        if len(src):
            agg = agg.index_add_(0, dst, self.m(torch.cat([x[src], e], 1)))
            deg = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst))).clamp(min=1)
            agg = agg / deg.unsqueeze(1)
        return self.cell(agg, state)


class GATLayer(nn.Module):
    def __init__(self, h, heads=2):
        super().__init__()
        self.hd, self.k = h // heads, heads
        self.w, self.we = nn.Linear(h, h, bias=False), nn.Linear(h, h, bias=False)
        self.a = nn.Parameter(torch.randn(heads, 3 * self.hd) * 0.1)

    def forward(self, x, e, src, dst):
        n = len(x)
        if len(src) == 0: return x
        z, ze = self.w(x).view(n, self.k, self.hd), self.we(e).view(len(e), self.k, self.hd)
        s = F.leaky_relu((torch.cat([z[src], z[dst], ze], -1) * self.a).sum(-1), 0.2)        # [E,k]
        al = torch.stack([seg_softmax(s[:, j], dst, n) for j in range(self.k)], 1)
        out = torch.zeros(n, self.k, self.hd).index_add_(0, dst, al.unsqueeze(-1) * (z[src] + ze))
        return F.elu(out.reshape(n, -1)) + x


class GCTNetwork(nn.Module):
    def __init__(self, node_dim, edge_dim, n_classes, hidden=64, dropout=0.2,
                 use_lstm=True, use_gat=True):
        super().__init__()
        self.g1, self.g2 = GCTLayer(node_dim, edge_dim, hidden), GCTLayer(hidden, hidden, hidden)
        self.lstm = EdgeAwareLSTM(hidden) if use_lstm else None
        self.gat = GATLayer(hidden) if use_gat else None
        self.hidden = hidden
        self.cls = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, seq, n_nodes):
        """seq: list over T snapshots of dict(src,dst,ea,nf). Returns (list of edge logits, edge->flow ids)."""
        st = (torch.zeros(n_nodes, self.hidden), torch.zeros(n_nodes, self.hidden))
        outs = []
        for g in seq:
            h, e = self.g1(g["nf"], g["ea"], g["src"], g["dst"])
            h, e = self.g2(h, e, g["src"], g["dst"])
            if self.lstm is not None:
                st = self.lstm(h, e, g["src"], g["dst"], st); h = st[0]
            if self.gat is not None:
                h = self.gat(h, e, g["src"], g["dst"])
            outs.append(self.cls(torch.cat([h[g["src"]], h[g["dst"]], e], 1)) if len(g["src"]) else torch.zeros(0, self.cls[-1].out_features))
        return outs
