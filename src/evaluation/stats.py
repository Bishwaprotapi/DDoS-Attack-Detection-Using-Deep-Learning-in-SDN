import numpy as np
from scipy import stats


def mean_ci(x, conf=0.95):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    if n < 2: return m, 0.0, (m, m)
    sd = x.std(ddof=1); h = stats.t.ppf((1 + conf) / 2, n - 1) * sd / np.sqrt(n)
    return m, sd, (m - h, m + h)


def bootstrap_ci(y, pred, fn, n=500, seed=0, conf=0.95):
    rng = np.random.RandomState(seed); N = len(y); v = []
    for _ in range(n):
        i = rng.randint(0, N, N); v.append(fn(y[i], pred[i]))
    lo, hi = np.percentile(v, [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100]); return float(lo), float(hi)


def mcnemar(y, pa, pb):
    """Exact McNemar test (two-sided binomial) on paired correctness."""
    a, b = (pa == y), (pb == y)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
    return dict(only_b_correct=n01, only_a_correct=n10, p=p)


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 else 0
    return float((a.mean() - b.mean()) / s) if s > 0 else float("nan")
