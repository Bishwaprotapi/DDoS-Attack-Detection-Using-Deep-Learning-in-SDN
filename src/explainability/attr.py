import numpy as np, torch


def integrated_gradients(model, X, target, steps=24, baseline=None):
    """IG w.r.t. standardised inputs; baseline = 0 (training mean). X: [N,F] float32, target: [N] class idx."""
    model.eval(); x = torch.from_numpy(X); b = torch.zeros_like(x) if baseline is None else baseline
    tot = torch.zeros_like(x); t = torch.from_numpy(target)
    for a in torch.linspace(1 / steps, 1, steps):
        xi = (b + a * (x - b)).requires_grad_(True)
        out = model(xi); sel = out.gather(1, t[:, None]).sum(); g, = torch.autograd.grad(sel, xi); tot += g
    return ((x - b) * tot / steps).detach().numpy()


def permutation_importance(predict_fn, X, y, metric, n_rep=2, seed=0):
    rng = np.random.RandomState(seed); base = metric(y, predict_fn(X)); imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        d = []
        for _ in range(n_rep):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); d.append(base - metric(y, predict_fn(Xp)))
        imp[j] = np.mean(d)
    return imp
