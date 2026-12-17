M("""
# SECTION 16 — HybridAttentionNet (project-defined; proposed architecture for the ablation study)
**Provenance.** No publication named *HybridAttentionNet* was found (web search, 2026-12). It is therefore defined here from the well-documented CNN + BiLSTM + attention + MLP IDS family and documented as project-defined.

**Formulation.** Input $x\\in\\mathbb R^{F}$ (standardised flow statistics). Three branches produce $d$-dimensional embeddings:
$h_{mlp}=\\phi(W_2\\,\\phi(\\mathrm{BN}(W_1x)))$;  $h_{cnn}=\\phi(W[\\mathrm{avg}\\Vert\\max](\\mathrm{Conv1D}(x)))$;  BiLSTM outputs $o_j$ over the *feature axis* $j=1..F$ with additive attention
$\\alpha_j=\\mathrm{softmax}_j(v^\\top\\tanh(Wo_j))$, $c=\\sum_j\\alpha_j o_j$, $h_{rnn}=\\phi(W_c c)$.
**Adaptive fusion:** $g=\\mathrm{softmax}(W_g[h_{mlp}\\Vert h_{cnn}\\Vert h_{rnn}])$, $f=\\sum_b g_b h_b$ (per-sample branch weights); head: $\\hat y=W_o\\,\\phi(W_f f)$.
**Limitation:** the CNN/BiLSTM operate along the *feature* axis (ordered groups of related statistics) — not time; rows of the CSV are independent flows. Whether this inductive bias helps is tested in the ablation (Section 26).
""")
C(src("hybrid_attention.py"))
M("""
# SECTION 17 — FT-Transformer (Gorishniy et al., NeurIPS 2021)
Feature Tokenizer: $t_j=x_jW_j+b_j$, prepend a learnable $[\\mathrm{CLS}]$ token; $L$ pre-norm Transformer blocks with multi-head self-attention
$\\mathrm{Attn}(Q,K,V)=\\mathrm{softmax}(QK^\\top/\\sqrt{d_h})V$ and ReGLU feed-forward $\\mathrm{FFN}(x)=(xW_1\\odot\\mathrm{ReLU}(xW_2))W_3$; prediction from $[\\mathrm{CLS}]$: $\\mathrm{Linear}(\\mathrm{ReLU}(\\mathrm{LN}(h_{cls})))$ (the first block omits the first LayerNorm as in the original). Only numerical features exist in InSDN, so no categorical embeddings are used. Dimensions are reduced for CPU training (d=32, L=2, 4 heads).
""")
C(src("ft_transformer.py"))
M("""
# SECTION 18 — GCTNetwork (Kalafy, Pashazadeh & Salehpour, Sci. Rep. 16:2305, 2026)
**Reproduced elements:** flows are *directed edges* between host nodes; node features are label-free aggregates of incident edges; two stacked **Gated Convolutional Temporal (GCT)** layers transform node and edge features jointly (edge-conditioned neighbour attention $\\alpha_{uv}=\\mathrm{softmax}_u\\,\\mathrm{LeakyReLU}(a^\\top[W h_u\\Vert Wh_v\\Vert W_ee_{uv}])$, gated update $h_v'=\\mathrm{ReLU}(g\\odot\\tanh(U[h_v\\Vert m_v])+(1-g)\\odot h_v)$); an **Edge-Aware LSTM** takes aggregated neighbour+edge messages and evolves a per-node state over consecutive graph snapshots; a **Graph Attention** layer with edge features; **edge-level classification** from $[h_u\\Vert h_v\\Vert e_{uv}]$.
**Adaptations (documented):** hidden 64 instead of 768 (CPU), our 43 selected edge features instead of 37, node features = mean/max of incident edges + log degrees (not the paper's six-operator 132-d vector), ports excluded, pure-PyTorch scatter ops. Snapshots = 4 consecutive windows of 64 flows from the real time order of one capture/class session (**no random reshaping**).
**Known caveat:** because InSDN attacks were captured as separate sessions, windows are mostly label-homogeneous; graph context (e.g. many distinct spoofed sources → one victim) is a genuine DDoS topology signal *but also a dataset artefact*, so GCTNetwork results must not be read as a like-for-like gain from a mixed-traffic deployment.
""")
C(src("gct_network.py"))
M("""
# SECTION 19 — Trans-KAN (adaptation)
Kolmogorov–Arnold layer (Liu et al. 2024): $y_o=\\sum_i\\big[w^b_{oi}\\,\\mathrm{SiLU}(x_i)+s_{oi}\\sum_k c_{oik}B_k(x_i)\\big]$ with cubic B-splines $B_k$ on a fixed grid. **Trans-KAN** = feature tokenizer + [CLS] (as in Section 17) + Transformer blocks whose position-wise FFN is a two-layer **KAN** (TFKAN idea, Fares et al. 2025) + KAN classification head on [CLS] (Transformer-KAN idea, Lu et al. 2025). *Published hyper-parameters were not verified; sizes here (d=16, 1 block, grid 4) are chosen for CPU feasibility.*
""")
C(src("trans_kan.py"))
C("""
# Architecture diagrams
def arch_diagram(title, blocks, fname):
    fig, ax = plt.subplots(figsize=(1.9 * len(blocks), 2.2)); ax.axis("off"); ax.set_xlim(0, len(blocks)); ax.set_ylim(0, 1)
    for i, (t, c) in enumerate(blocks):
        ax.add_patch(plt.Rectangle((i + .06, .25), .82, .5, color=c, alpha=.85)); ax.text(i + .47, .5, t, ha="center", va="center", fontsize=8, wrap=True)
        if i: ax.annotate("", xy=(i + .06, .5), xytext=(i - .12, .5), arrowprops=dict(arrowstyle="->"))
    ax.set_title(title, fontsize=10); savefig(fname, fig)
arch_diagram("HybridAttentionNet", [("flow features\\n(F=%d)" % NF, "#ddd"), ("MLP | Conv1D | BiLSTM\\n+ additive attention", "#9ecae1"), ("adaptive gated\\nfusion", "#fdae6b"), ("MLP head", "#a1d99b"), ("class logits", "#ddd")], "arch_hybrid_attention")
arch_diagram("FT-Transformer", [("flow features", "#ddd"), ("feature tokenizer\\n+ [CLS]", "#9ecae1"), ("L x (MHSA +\\nReGLU FFN)", "#fdae6b"), ("LN-ReLU-Linear\\non [CLS]", "#a1d99b"), ("class logits", "#ddd")], "arch_ft_transformer")
arch_diagram("GCTNetwork", [("flow graph\\n(host nodes, flow edges)", "#ddd"), ("2 x GCT layer\\n(node+edge, gated)", "#9ecae1"), ("Edge-Aware LSTM\\n(over snapshots)", "#fdae6b"), ("GAT layer", "#fcbba1"), ("edge classifier", "#a1d99b")], "arch_gct_network")
arch_diagram("Trans-KAN", [("flow features", "#ddd"), ("feature tokenizer\\n+ [CLS]", "#9ecae1"), ("Transformer block\\nKAN-FFN", "#fdae6b"), ("KAN head", "#a1d99b"), ("class logits", "#ddd")], "arch_trans_kan")
""")
C("""
def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
NODE_DIM = 2 * NF + 2
print({n: nparams(m) for n, m in [("HybridAttentionNet", HybridAttentionNet(NF, NCLS)), ("FT-Transformer", FTTransformer(NF, NCLS)),
                                  ("GCTNetwork", GCTNetwork(NODE_DIM, NF, NCLS)), ("Trans-KAN", TransKAN(NF, NCLS, d=16, layers=1, kan_hidden=16, grid=4))]})
""")
M("""
# SECTION 20 — Model Training (shared protocol)
Identical for all models: AdamW (wd 1e-4), `ReduceLROnPlateau` on validation macro-F1, early stopping (patience 4), best-validation-F1 checkpoint, gradient clipping 5, √-inverse-frequency class weights. Tabular models train on a class-capped subset of the training split (≤ `cap` flows per class; GCTNetwork trains on all training flows of the same split, weighted). Validation drives model selection; the test split is used **once** per final run. Runs are cached to `results/metrics/runs_cache.pkl` so an interrupted execution resumes.
""")
C("""
CACHE = f"{RES}/metrics/runs_cache.pkl"
RUNS = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
def save_cache(): pickle.dump(RUNS, open(CACHE, "wb"))
CK = {"HybridAttentionNet": "hybrid_attention", "FT-Transformer": "ft_transformer", "GCTNetwork": "gct_network", "Trans-KAN": "trans_kan"}
os.makedirs(f"{ROOT}/saved_models", exist_ok=True)
for v in CK.values(): os.makedirs(f"{ROOT}/saved_models/{v}" + ("" if MODE == "full" else "/_smoke"), exist_ok=True)
def ckpt_path(name, tag):
    d = f"{ROOT}/saved_models/{CK.get(name, 'baselines')}" + ("" if MODE == "full" else "/_smoke"); os.makedirs(d, exist_ok=True)
    return f"{d}/{tag}.pt"

DEFAULT_HP = {
  "HybridAttentionNet": (dict(d=64, dropout=0.2), dict(lr=2e-3)),
  "FT-Transformer":     (dict(d=32, layers=2), dict(lr=2e-3)),
  "Trans-KAN":          (dict(d=16, layers=1, kan_hidden=16, grid=4), dict(lr=2e-3)),
  "GCTNetwork":         (dict(hidden=64), dict(lr=2e-3)),
}
TAB_FACTORY = {"HybridAttentionNet": lambda C, kw, nf=NF: HybridAttentionNet(nf, C, **kw),
               "FT-Transformer": lambda C, kw, nf=NF: FTTransformer(nf, C, **kw),
               "Trans-KAN": lambda C, kw, nf=NF: TransKAN(nf, C, **kw)}
BASE_NN = {"MLP": dict(use_cnn=False, use_bilstm=False, use_attention=False, adaptive_fusion=False),
           "CNN": dict(use_mlp=False, use_bilstm=False, use_attention=False, adaptive_fusion=False),
           "BiLSTM": dict(use_mlp=False, use_cnn=False, use_attention=False, adaptive_fusion=False)}
for k, v in BASE_NN.items(): TAB_FACTORY[k] = (lambda v: (lambda C, kw, nf=NF: HybridAttentionNet(nf, C, **{**kw, **v})))(v); DEFAULT_HP[k] = (dict(d=64, dropout=0.2), dict(lr=2e-3))

TE = np.where(s == 2)[0]; TR = np.where(s == 0)[0]; VA = np.where(s == 1)[0]
def labels(task): return yb if task == "binary" else y
def ncls(task): return 2 if task == "binary" else NCLS

# graph chunks are built once (real time order, per session block)
CHUNKS = build_chunks(df, X)
CH = {k: [c for c in CHUNKS if c["split"] == k] for k in (0, 1, 2)}
print("graph chunks train/val/test:", [len(CH[k]) for k in (0, 1, 2)])

def run_deep(name, task, seed, hp=None, epochs=None, tag=None, tr=None, va=None, te=None, chunks=None, Xa=None, force=False):
    \"\"\"Train one deep model; returns cached dict(P on test, metrics, cm, info, hp). tr/va/te are flow-index arrays (default protocol split).\"\"\"
    tag = tag or f"{task}_seed{seed}"; key = (name, tag)
    if key in RUNS and not force: return RUNS[key]
    mk, fk = hp or DEFAULT_HP[name]; ep = epochs or CFG["epochs"]
    tr = TR if tr is None else tr; va = VA if va is None else va; te = TE if te is None else te
    Xa = X if Xa is None else Xa; lab = labels(task); C = ncls(task); set_seed(seed)
    ck = ckpt_path(name, tag); quiet = lambda *a: None
    if name == "GCTNetwork":
        ch = chunks or CH
        nf_ = Xa.shape[1]; m = GCTNetwork(2 * nf_ + 2, nf_, C, **mk)
        cw = class_weights(lab[tr], C)
        info = fit_graph(m, ch[0], ch[1], lab, len(df), C, epochs=ep, bs=8, seed=seed, ckpt=ck, class_w=cw, patience=CFG["patience"], log=quiet, **fk)
        Pall, seen = predict_graph(m, ch[2], lab, len(df), C); P = Pall[te]
    else:
        m = TAB_FACTORY[name](C, mk, Xa.shape[1])
        info = fit_tabular(m, Xa[tr], lab[tr], Xa[va], lab[va], C, epochs=ep, bs=1024, seed=seed, cap=CFG["cap"], ckpt=ck, patience=CFG["patience"], log=quiet, **fk)
        P = predict_proba(m, Xa[te])
    met, cm = evaluate(lab[te], P)
    info["params"] = nparams(m); info["ckpt_bytes"] = os.path.getsize(ck)
    RUNS[key] = dict(P=P.astype("float32"), metrics=met, cm=cm, info=info, hp=(mk, fk), te=te); save_cache()
    print(f"[{name:20s}|{tag:18s}] F1m={met['f1_macro']:.4f} acc={met['accuracy']:.4f} time={info['train_time_s']:.0f}s ep={info['epochs_run']}")
    return RUNS[key]

def full_proba(clf, Xs, C, present):
    p = clf.predict_proba(Xs); out = np.zeros((len(Xs), C), "float32"); out[:, list(present)] = p; return out
def run_sklearn(name, task, seed, tag=None, tr=None, te=None, Xa=None, force=False):
    tag = tag or f"{task}_seed{seed}"; key = (name, tag)
    if key in RUNS and not force: return RUNS[key]
    tr = TR if tr is None else tr; te = TE if te is None else te; Xa = X if Xa is None else Xa; lab = labels(task); C = ncls(task)
    idx = tr[cap_per_class(lab[tr], CFG["cap"], seed)]
    clf = make_baselines(C, seed)[name]; t0 = time.time(); present = np.unique(lab[idx]); clf.fit(Xa[idx], np.searchsorted(present, lab[idx])); tt = time.time() - t0   # contiguous labels (XGBoost)
    P = full_proba(clf, Xa[te], C, present); met, cm = evaluate(lab[te], P)
    RUNS[key] = dict(P=P, metrics=met, cm=cm, info=dict(train_time_s=tt, history=[], params=None, n_train=len(idx)), hp=None, te=te); save_cache()
    print(f"[{name:20s}|{tag:18s}] F1m={met['f1_macro']:.4f} acc={met['accuracy']:.4f} time={tt:.0f}s"); return RUNS[key]
""")
M("""
# SECTION 21 — Hyperparameter Tuning
Small, equal-budget search per deep architecture (3 candidates, 1 seed, `tune_epochs` epochs) on the **validation** macro-F1 of the multiclass task; the winner is used for all final runs. A short search is a limitation (documented); it is not an exhaustive optimisation.
""")
C("""
GRID = {
 "HybridAttentionNet": [(dict(d=64, dropout=.2), dict(lr=2e-3)), (dict(d=96, dropout=.3), dict(lr=1e-3)), (dict(d=64, dropout=.1), dict(lr=3e-3))],
 "FT-Transformer":     [(dict(d=32, layers=2), dict(lr=2e-3)), (dict(d=48, layers=2), dict(lr=1e-3)), (dict(d=32, layers=3), dict(lr=2e-3))],
 "Trans-KAN":          [(dict(d=16, layers=1, kan_hidden=16, grid=4), dict(lr=2e-3)), (dict(d=16, layers=2, kan_hidden=16, grid=4), dict(lr=1e-3)), (dict(d=16, layers=1, kan_hidden=32, grid=5), dict(lr=2e-3))],
 "GCTNetwork":         [(dict(hidden=48), dict(lr=2e-3)), (dict(hidden=64), dict(lr=2e-3)), (dict(hidden=96), dict(lr=1e-3))]}
TUNE_FILE = f"{RES}/metrics/hyperparameter_tuning.json"
if os.path.exists(TUNE_FILE): tune = json.load(open(TUNE_FILE))
else:
    tune = []
    for name, cands in GRID.items():
        for i, hp in enumerate(cands):
            r = run_deep(name, "multiclass", 100 + i, hp=hp, epochs=CFG["tune_epochs"], tag=f"tune{i}")
            tune.append(dict(model=name, cand=i, hp=json.dumps(hp), val_f1_macro=r["info"]["best_val_f1"], time_s=r["info"]["train_time_s"]))
    json.dump(tune, open(TUNE_FILE, "w"), indent=1)
tune_df = pd.DataFrame(tune); display(tune_df)
BEST_HP = {}
for name, cands in GRID.items():
    sub = tune_df[tune_df.model == name]; BEST_HP[name] = cands[int(sub.loc[sub.val_f1_macro.idxmax(), "cand"])]
print({k: v for k, v in BEST_HP.items()})
for k in BASE_NN: BEST_HP[k] = DEFAULT_HP[k]
tune_df.to_csv(f"{RES}/metrics/hyperparameter_tuning.csv", index=False)
""")
C("""
DEEP = ["HybridAttentionNet", "FT-Transformer", "GCTNetwork", "Trans-KAN"]
NN_BASE = list(BASE_NN); ML_BASE = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]
""")
M("""
# SECTION 22 — Binary Classification (Normal vs attack)
Final runs on the independent test split; `seeds` independent initialisations/shuffles (same data split).
""")
C("""
def run_task(task):
    for seed in CFG["seeds"]:
        for n in DEEP + NN_BASE: run_deep(n, task, seed, hp=BEST_HP[n])
        for n in ML_BASE: run_sklearn(n, task, seed)
run_task("binary")
""")
M("# SECTION 23 — Multiclass Classification (8 InSDN classes)")
C("run_task('multiclass')")
M("""
# SECTION 24 — Model Evaluation
""")
C("""
ALL = DEEP + NN_BASE + ML_BASE
def table(task, keys=("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "mcc", "roc_auc", "pr_auc")):
    rows = []
    for n in ALL:
        ms = [RUNS[(n, f"{task}_seed{sd}")]["metrics"] for sd in CFG["seeds"] if (n, f"{task}_seed{sd}") in RUNS]
        if not ms: continue
        r = {"model": n, "n_seeds": len(ms)}
        for k in keys:
            m, sd_, ci = S.mean_ci([q[k] for q in ms]); r[k] = f"{m:.4f} ± {sd_:.4f}"; r[k + "_mean"] = m
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")
TB, TM = table("binary"), table("multiclass")
show = lambda t: t[[c for c in t.columns if not c.endswith("_mean")]]
print("BINARY (test, mean ± SD over seeds)"); display(show(TB)); print("MULTICLASS"); display(show(TM))
TB.to_csv(f"{RES}/metrics/test_binary_summary.csv"); TM.to_csv(f"{RES}/metrics/test_multiclass_summary.csv")
""")
C("""
# comparison bars (Accuracy / Precision / Recall / Macro-F1 / Weighted-F1 / ROC-AUC / PR-AUC)
for task, T in (("binary", TB), ("multiclass", TM)):
    ms = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc", "pr_auc"]
    fig, ax = plt.subplots(figsize=(15, 4.5)); T[[m + "_mean" for m in ms]].rename(columns=lambda c: c[:-5]).plot(kind="bar", ax=ax, width=.85)
    ax.set_ylim(max(0, T[[m + "_mean" for m in ms]].min().min() - .05), 1.005); ax.set_title(f"{task}: test metrics (mean over seeds)"); ax.legend(ncol=7, fontsize=8, loc="lower center"); plt.xticks(rotation=40, ha="right")
    savefig(f"compare_metrics_{task}")
""")
C("""
# training curves (seed 0, multiclass): accuracy, loss, LR, stability
fig, axs = plt.subplots(2, 3, figsize=(17, 8))
for n in DEEP:
    h = pd.DataFrame(RUNS[(n, "multiclass_seed0")]["info"]["history"])
    for a, c in zip(axs.ravel(), ["train_acc", "val_acc", "train_loss", "val_loss", "lr", "val_f1_macro"]): a.plot(h.epoch, h[c], marker="o", ms=3, label=n); a.set_title(c)
axs[0, 0].legend(); axs[1, 1].set_yscale("log"); axs[1, 1].set_yscale("log"); plt.tight_layout(); savefig("training_curves_multiclass")
""")
C("""
# confusion matrices (seed 0, multiclass; counts and row-normalised) for the four required models
fig, axs = plt.subplots(2, 4, figsize=(22, 9))
for j, n in enumerate(DEEP):
    cm = RUNS[(n, "multiclass_seed0")]["cm"]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axs[0, j], cbar=False, annot_kws=dict(size=7)); axs[0, j].set_title(n)
    sns.heatmap(cm / cm.sum(1, keepdims=True).clip(1), annot=True, fmt=".2f", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axs[1, j], cbar=False, annot_kws=dict(size=7)); axs[1, j].set_title(n + " (normalised)")
plt.tight_layout(); savefig("confusion_matrices_multiclass")
""")
C("""
# ROC / PR curves: binary (all four) and per-class one-vs-rest (best model by macro-F1)
from sklearn.metrics import roc_curve, precision_recall_curve, auc
fig, ax = plt.subplots(1, 2, figsize=(13, 5)); yt = yb[TE]
for n in DEEP + ["XGBoost", "LightGBM"]:
    P = RUNS[(n, "binary_seed0")]["P"][:, 1]; f, t, _ = roc_curve(yt, P); ax[0].plot(f, t, label=f"{n} (AUC {auc(f, t):.4f})")
    p_, r_, _ = precision_recall_curve(yt, P); ax[1].plot(r_, p_, label=f"{n} (AP {RUNS[(n, 'binary_seed0')]['metrics']['pr_auc']:.4f})")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].set_title("Binary ROC (test, seed 0)"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Binary precision-recall"); ax[1].legend(fontsize=8); ax[0].set_xlim(0, .2); ax[0].set_ylim(.8, 1.005); plt.tight_layout(); savefig("roc_pr_binary")
BEST = TM.loc[DEEP, "f1_macro_mean"].idxmax(); print("best deep model (multiclass macro-F1):", BEST)
P = RUNS[(BEST, "multiclass_seed0")]["P"]; ym = y[TE]; fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for i, c in enumerate(classes):
    if (ym == i).sum() < 2: continue
    f, t, _ = roc_curve(ym == i, P[:, i]); ax[0].plot(f, t, label=f"{c} ({auc(f, t):.3f})")
    p_, r_, _ = precision_recall_curve(ym == i, P[:, i]); ax[1].plot(r_, p_, label=c)
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title(f"{BEST}: per-class ROC (OvR)"); ax[0].legend(fontsize=7); ax[1].set_title("per-class PR"); plt.tight_layout(); savefig("roc_pr_multiclass_best")
""")
C("""
# per-class metrics and error analysis
from sklearn.metrics import classification_report
rows = []
for n in DEEP:
    rep = classification_report(y[TE], RUNS[(n, "multiclass_seed0")]["P"].argmax(1), labels=range(NCLS), target_names=classes, output_dict=True, zero_division=0)
    for c in classes: rows.append(dict(model=n, cls=c, **{k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}))
pc = pd.DataFrame(rows); pc.to_csv(f"{RES}/metrics/per_class_metrics_multiclass.csv", index=False)
fig, ax = plt.subplots(figsize=(13, 4)); sns.barplot(data=pc, x="cls", y="f1-score", hue="model", ax=ax); ax.set_title("Per-class F1 (test, seed 0). Support of U2R/BOTNET/Web-Attack is tiny — interpret with care"); savefig("per_class_f1")
display(pc.pivot(index="cls", columns="model", values="support").iloc[:, :1].rename(columns=lambda c: "test support"))
cm = RUNS[(BEST, "multiclass_seed0")]["cm"].copy(); np.fill_diagonal(cm, 0)
conf = pd.DataFrame([(classes[i], classes[j], cm[i, j]) for i in range(NCLS) for j in range(NCLS) if cm[i, j] > 0], columns=["true", "predicted", "n"]).sort_values("n", ascending=False)
print(f"Top confusions ({BEST})"); display(conf.head(8)); conf.to_csv(f"{RES}/metrics/error_analysis_best.csv", index=False)
""")
M("""
# SECTION 25 — Statistical Analysis
* **Seeds:** mean ± SD and 95 % t-intervals over independent training runs (only 3 seeds → intervals are wide; this is a stated limitation).
* **Paired test-set comparison:** exact McNemar test on per-flow correctness (seed 0), Holm-adjusted across all pairs; this tests whether two *trained models* differ on the same test flows, **not** generalisation across training sets.
* **Bootstrap 95 % CI** of the test macro-F1 (resampling test flows). **Effect size:** Cohen's d across seeds (indicative only for n=3).
""")
C("""
rows = []
for task in ("binary", "multiclass"):
    for n in DEEP + ML_BASE:
        v = [RUNS[(n, f"{task}_seed{sd}")]["metrics"]["f1_macro"] for sd in CFG["seeds"]]; m, sd_, ci = S.mean_ci(v)
        P = RUNS[(n, f"{task}_seed0")]["P"]; lab = labels(task)[TE]
        from sklearn.metrics import f1_score
        bl, bh = S.bootstrap_ci(lab, P.argmax(1), lambda a, b: f1_score(a, b, average="macro", zero_division=0), n=CFG["boot"])
        rows.append(dict(task=task, model=n, f1_macro_mean=m, sd=sd_, ci95_seeds_lo=ci[0], ci95_seeds_hi=ci[1], boot95_lo=bl, boot95_hi=bh))
ci_df = pd.DataFrame(rows); display(ci_df.round(4)); ci_df.to_csv(f"{RES}/statistical_analysis/confidence_intervals.csv", index=False)
""")
C("""
for task in ("binary", "multiclass"):
    names = DEEP + ["RandomForest", "XGBoost", "LightGBM"]; lab = labels(task)[TE]; pr = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = RUNS[(names[i], f"{task}_seed0")]["P"].argmax(1), RUNS[(names[j], f"{task}_seed0")]["P"].argmax(1)
            r = S.mcnemar(lab, a, b); pr.append(dict(A=names[i], B=names[j], **r))
    pdf = pd.DataFrame(pr); pdf["p_holm"] = S.holm(pdf.p.values); pdf["significant_0.05"] = pdf.p_holm < .05
    sd_ = {n: [RUNS[(n, f"{task}_seed{k}")]["metrics"]["f1_macro"] for k in CFG["seeds"]] for n in names}
    pdf["cohens_d_f1_A_vs_B"] = [S.cohens_d(sd_[a], sd_[b]) if len(CFG["seeds"]) > 1 else np.nan for a, b in zip(pdf.A, pdf.B)]
    print(task); display(pdf.round(4)); pdf.to_csv(f"{RES}/statistical_analysis/mcnemar_{task}.csv", index=False)
""")
