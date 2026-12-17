"""Shared training protocol for all four models (same optimiser family, LR schedule, early stopping,
weighted loss, seeds). Tabular models: mini-batches of flows. GCTNetwork: mini-batches of graph chunks."""
import time, copy, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from ..preprocessing.graphs import collate

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def class_weights(y, C):
    cnt = np.bincount(y, minlength=C).astype("float64").clip(1)
    w = (1 / np.sqrt(cnt)); w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def cap_per_class(y, cap, seed):
    rng = np.random.RandomState(seed); keep = []
    for c in np.unique(y):
        i = np.where(y == c)[0]
        keep.append(rng.choice(i, cap, replace=False) if len(i) > cap else i)
    return np.sort(np.concatenate(keep))


@torch.no_grad()
def predict_proba(model, X, bs=4096):
    model.eval(); out = []; dev = next(model.parameters()).device
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(torch.from_numpy(X[i:i + bs]).to(dev)), 1).cpu())
    return torch.cat(out).numpy()


def fit_tabular(model, Xtr, ytr, Xva, yva, C, epochs=30, bs=512, lr=2e-3, wd=1e-4, patience=6,
                seed=0, cap=20000, ckpt=None, log=print):
    set_seed(seed); model.to(DEVICE)
    idx = cap_per_class(ytr, cap, seed); Xtr, ytr = Xtr[idx], ytr[idx]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    lossf = nn.CrossEntropyLoss(weight=class_weights(ytr, C).to(DEVICE))
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, bad, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt)); tl, tc = 0.0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2: continue
            xb, yb = Xt[b].to(DEVICE), yt[b].to(DEVICE)
            opt.zero_grad(); out = model(xb); loss = lossf(out, yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl += loss.item() * len(b); tc += (out.argmax(1) == yb).sum().item()
        pv = predict_proba(model, Xva)
        vl = F.nll_loss(torch.log(torch.from_numpy(pv) + 1e-9), torch.from_numpy(yva)).item()
        vf = f1_score(yva, pv.argmax(1), average="macro", zero_division=0)
        sched.step(vf)
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(Xt), train_acc=tc / len(Xt), val_loss=vl,
                         val_acc=float((pv.argmax(1) == yva).mean()), val_f1_macro=vf, lr=opt.param_groups[0]["lr"]))
        log(f"  ep{ep + 1:02d} loss {tl / len(Xt):.4f} val_loss {vl:.4f} val_F1m {vf:.4f}")
        if vf > best + 1e-4: best, bad, best_state = vf, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    if ckpt: torch.save(best_state, ckpt)
    return dict(history=hist, train_time_s=time.time() - t0, best_val_f1=best, epochs_run=len(hist), n_train=len(Xtr))


def _graph_batches(chunks, bs, rng=None):
    order = np.arange(len(chunks))
    if rng is not None: rng.shuffle(order)
    for i in range(0, len(order), bs):
        yield [chunks[j] for j in order[i:i + bs]]


def graph_forward(model, batch, y_flow, to_dev=True):
    seq, N = collate(batch)
    outs = model(seq, N)
    logits = torch.cat(outs); flows = np.concatenate([s["flow"] for s in seq])
    return logits, flows


@torch.no_grad()
def predict_graph(model, chunks, y_flow, N_flows, C, bs=16):
    model.eval(); P = np.zeros((N_flows, C), "float32"); seen = np.zeros(N_flows, bool)
    for b in _graph_batches(chunks, bs):
        lg, fl = graph_forward(model, b, y_flow)
        P[fl] = torch.softmax(lg, 1).numpy(); seen[fl] = True
    return P, seen


def fit_graph(model, tr, va, y_flow, N_flows, C, epochs=30, bs=8, lr=2e-3, wd=1e-4, patience=6, seed=0,
              ckpt=None, log=print, class_w=None):
    set_seed(seed); rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    lossf = nn.CrossEntropyLoss(weight=class_w)
    yt = torch.from_numpy(y_flow)
    va_idx = np.concatenate([s["flow"] for c in va for s in c["steps"]])
    best, best_state, bad, hist = -1, None, 0, []; t0 = time.time()
    for ep in range(epochs):
        model.train(); tl = tc = n = 0
        for b in _graph_batches(tr, bs, rng):
            lg, fl = graph_forward(model, b, y_flow)
            if len(fl) == 0: continue
            yb = yt[fl]; opt.zero_grad(); loss = lossf(lg, yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl += loss.item() * len(fl); tc += (lg.argmax(1) == yb).sum().item(); n += len(fl)
        P, _ = predict_graph(model, va, y_flow, N_flows, C)
        pv = P[va_idx]; yv = y_flow[va_idx]
        vl = F.nll_loss(torch.log(torch.from_numpy(pv) + 1e-9), torch.from_numpy(yv)).item()
        vf = f1_score(yv, pv.argmax(1), average="macro", zero_division=0); sched.step(vf)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, train_acc=tc / n, val_loss=vl,
                         val_acc=float((pv.argmax(1) == yv).mean()), val_f1_macro=vf, lr=opt.param_groups[0]["lr"]))
        log(f"  ep{ep + 1:02d} loss {tl / n:.4f} val_loss {vl:.4f} val_F1m {vf:.4f}")
        if vf > best + 1e-4: best, bad, best_state = vf, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    if ckpt: torch.save(best_state, ckpt)
    return dict(history=hist, train_time_s=time.time() - t0, best_val_f1=best, epochs_run=len(hist), n_train=int(sum(len(s["flow"]) for c in tr for s in c["steps"])))
