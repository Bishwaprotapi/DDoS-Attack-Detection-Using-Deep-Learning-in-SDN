"""Genuine flow graphs for GCTNetwork. Node = host IP, edge = flow (src->dst), edge attrs =
preprocessed flow features (ports excluded, same inputs as tabular models). A *chunk* is one
split block of BLOCK=256 consecutive flows of one (capture,class) session, cut into T=4
consecutive windows of W=64 flows (real time order, nothing shuffled). Node features are
label-free aggregates of incident edges (mean, max, in/out degree)."""
import numpy as np, torch


def build_chunks(df, X, T=4, W=64):
    """df must contain session, order, block, split, Src IP, Dst IP; row i <-> X[i]."""
    chunks = []
    for (s, b), g in df.groupby(["session", "block"], sort=False):
        g = g.sort_values("order")
        idx = g.index.values
        ips = np.unique(np.concatenate([g["Src IP"].values, g["Dst IP"].values]))
        nid = {ip: i for i, ip in enumerate(ips)}
        src = np.array([nid[v] for v in g["Src IP"]]); dst = np.array([nid[v] for v in g["Dst IP"]])
        win = np.minimum(np.arange(len(g)) // W, T - 1)
        steps = []
        for t in range(T):
            m = win == t
            e = idx[m]
            ea = torch.from_numpy(X[e]) if m.any() else torch.zeros(0, X.shape[1])
            steps.append(dict(src=torch.from_numpy(src[m]), dst=torch.from_numpy(dst[m]), ea=ea, flow=e))
        chunks.append(dict(n=len(ips), steps=steps, split=int(g["split"].iloc[0]), session=s))
    return chunks


def collate(chunks, T=4):
    """Merge chunks into one batched temporal graph sequence (node ids offset)."""
    off, N = 0, sum(c["n"] for c in chunks)
    seq = [dict(src=[], dst=[], ea=[], flow=[]) for _ in range(T)]
    for c in chunks:
        for t, st in enumerate(c["steps"]):
            seq[t]["src"].append(st["src"] + off); seq[t]["dst"].append(st["dst"] + off)
            seq[t]["ea"].append(st["ea"]); seq[t]["flow"].append(st["flow"])
        off += c["n"]
    out = []
    for s in seq:
        src, dst = torch.cat(s["src"]), torch.cat(s["dst"])
        ea = torch.cat(s["ea"]); fl = np.concatenate(s["flow"])
        # label-free node features: mean/max of incident edge attrs + in/out degree
        F_ = ea.shape[1]
        nf = torch.zeros(N, 2 * F_ + 2)
        if len(src):
            for idx_, deg_col in ((src, 0), (dst, 1)):
                cnt = torch.zeros(N).index_add_(0, idx_, torch.ones(len(idx_)))
                nf[:, deg_col + 2 * F_] = cnt
            both = torch.cat([src, dst]); eb = torch.cat([ea, ea])
            tot = torch.zeros(N, F_).index_add_(0, both, eb); c_ = (nf[:, 2 * F_] + nf[:, 2 * F_ + 1]).clamp(min=1)
            nf[:, :F_] = tot / c_.unsqueeze(1)
            mx = torch.full((N, F_), -1e9).scatter_reduce(0, both.unsqueeze(1).expand(-1, F_), eb, "amax")
            nf[:, F_:2 * F_] = torch.where(mx < -1e8, torch.zeros_like(mx), mx)
            nf[:, 2 * F_:] = torch.log1p(nf[:, 2 * F_:])
        out.append(dict(src=src, dst=dst, ea=ea, nf=nf, flow=fl))
    return out, N
