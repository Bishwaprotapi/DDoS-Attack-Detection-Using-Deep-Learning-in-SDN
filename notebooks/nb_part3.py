M("""
# SECTION 26 — Ablation Study
HybridAttentionNet (the proposed/project-defined model): remove one component at a time (multiclass, same protocol and seeds). GCTNetwork: remove the Edge-Aware LSTM or the GAT layer. Variants only exist for components that are actually in the architectures.
""")
C("""
ABL = {"full": {}, "w/o attention": dict(use_attention=False), "w/o CNN": dict(use_cnn=False), "w/o BiLSTM": dict(use_bilstm=False),
       "w/o MLP": dict(use_mlp=False), "w/o adaptive fusion (concat)": dict(adaptive_fusion=False)}
abl_rows = []
for vname, flags in ABL.items():
    for sd in CFG["abl_seeds"]:
        key = ("HybridAttentionNet", f"abl_{vname}_s{sd}")
        if vname == "full": r = run_deep("HybridAttentionNet", "multiclass", sd, hp=BEST_HP["HybridAttentionNet"])
        else:
            if key not in RUNS:
                mk, fk = BEST_HP["HybridAttentionNet"]; set_seed(sd); m = HybridAttentionNet(NF, NCLS, **{**mk, **flags}); ck = ckpt_path("HybridAttentionNet", f"abl_{vname.replace('/', '').replace(' ', '_')}_s{sd}")
                info = fit_tabular(m, X[TR], y[TR], X[VA], y[VA], NCLS, epochs=CFG["epochs"], bs=1024, seed=sd, cap=CFG["cap"], ckpt=ck, patience=CFG["patience"], log=lambda *a: None, **fk)
                P = predict_proba(m, X[TE]); met, cm = evaluate(y[TE], P); info["params"] = nparams(m)
                RUNS[key] = dict(P=P, metrics=met, cm=cm, info=info, hp=None, te=TE); save_cache()
            r = RUNS[key]
        abl_rows.append(dict(variant=vname, seed=sd, params=r["info"].get("params"), **{k: r["metrics"][k] for k in ("accuracy", "f1_macro", "f1_weighted", "mcc")}))
for vname, kw in {"GCT w/o Edge-Aware LSTM": dict(use_lstm=False), "GCT w/o GAT": dict(use_gat=False)}.items():
    for sd in CFG["abl_seeds"]:
        key = ("GCTNetwork", f"abl_{vname}_s{sd}")
        if key not in RUNS:
            mk, fk = BEST_HP["GCTNetwork"]; set_seed(sd); m = GCTNetwork(NODE_DIM, NF, NCLS, **{**mk, **kw})
            info = fit_graph(m, CH[0], CH[1], y, len(df), NCLS, epochs=CFG["epochs"], bs=8, seed=sd, class_w=class_weights(y[TR], NCLS), patience=CFG["patience"], log=lambda *a: None, ckpt=ckpt_path("GCTNetwork", f"abl_{vname.replace(' ', '_').replace('/', '')}_s{sd}"), **fk)
            Pall, _ = predict_graph(m, CH[2], y, len(df), NCLS); P = Pall[TE]; met, cm = evaluate(y[TE], P); info["params"] = nparams(m)
            RUNS[key] = dict(P=P, metrics=met, cm=cm, info=info, hp=None, te=TE); save_cache()
        r = RUNS[key]; abl_rows.append(dict(variant=vname, seed=sd, params=r["info"]["params"], **{k: r["metrics"][k] for k in ("accuracy", "f1_macro", "f1_weighted", "mcc")}))
for sd in CFG["abl_seeds"]:
    r = RUNS[("GCTNetwork", f"multiclass_seed{sd}")]; abl_rows.append(dict(variant="GCT full", seed=sd, params=r["info"]["params"], **{k: r["metrics"][k] for k in ("accuracy", "f1_macro", "f1_weighted", "mcc")}))
abl = pd.DataFrame(abl_rows); ab_sum = abl.groupby("variant", sort=False).agg(params=("params", "first"), acc_mean=("accuracy", "mean"), f1m_mean=("f1_macro", "mean"), f1m_sd=("f1_macro", "std"), f1w_mean=("f1_weighted", "mean"), mcc_mean=("mcc", "mean"))
display(ab_sum.round(4)); abl.to_csv(f"{RES}/ablation/ablation_runs.csv", index=False); ab_sum.to_csv(f"{RES}/ablation/ablation_summary.csv")
fig, ax = plt.subplots(figsize=(11, 4)); ab_sum.f1m_mean.plot(kind="barh", xerr=ab_sum.f1m_sd.fillna(0), ax=ax); ax.set_title("Ablation: test macro-F1 (mean ± SD over seeds)"); ax.set_xlim(max(0, ab_sum.f1m_mean.min() - .08), min(1, ab_sum.f1m_mean.max() + .03)); savefig("ablation")
""")
M("""
# SECTION 27 — Cross-Dataset (Cross-Capture) Evaluation
**Datasets considered:** InSDN is the only SDN dataset that is available offline in this workspace. The other candidates named in the research plan (CIC-DDoS2019, LR-HR DDoS 2024, "DDoS SDN dataset") were **not downloaded here and have different feature definitions**; no result is reported for them (see `research/dataset_investigation.md`).
**What is evaluated instead — cross-capture / cross-environment shift inside InSDN:** the OVS-hosted-victim capture and the Metasploitable-2-victim capture have different victims, services and attack tools. Model is trained on capture A (+ the Normal capture, train part) and tested on capture B (all of its flows; Normal test flows from the held-out Normal test split). *Caveat:* Normal traffic comes from a single capture in both directions, so false-positive behaviour under true environment shift cannot be measured. Preprocessing is **re-fitted** on the training capture only. U2R (absent in OVS) is excluded from the forward direction.
""")
C("""
def cross_eval(train_cap, test_cap, task, drop_cls=()):
    cap = df["capture"].values; lab_ = df["Label"].values
    trm = ((cap == train_cap) | (cap == "Normal")) & (s == 0); vam = ((cap == train_cap) | (cap == "Normal")) & (s == 1)
    tem = (cap == test_cap) | ((cap == "Normal") & (s == 2)); tem &= ~np.isin(lab_, list(drop_cls))
    trm &= ~np.isin(lab_, list(drop_cls)); vam &= ~np.isin(lab_, list(drop_cls))
    p2 = Preprocessor().fit(df.loc[trm, feats]); Xx = p2.transform(df[feats])
    tr_, va_, te_ = np.where(trm)[0], np.where(vam)[0], np.where(tem)[0]
    # graph chunks over the re-scaled features; session split is replaced by capture membership
    allc = build_chunks(df, Xx); tag = f"x_{train_cap}to{test_cap}_{task}"
    chs = {0: [c for c in allc if c["session"].split("|")[0] in (train_cap, "Normal") and c["split"] == 0],
           1: [c for c in allc if c["session"].split("|")[0] in (train_cap, "Normal") and c["split"] == 1],
           2: [c for c in allc if (c["session"].split("|")[0] == test_cap or (c["session"].startswith("Normal") and c["split"] == 2)) and c["session"].split("|")[1] not in drop_cls]}
    out = {}
    for n in DEEP + ["XGBoost", "LightGBM", "RandomForest"]:
        r = run_sklearn(n, task, 0, tag=tag, tr=tr_, te=te_, Xa=Xx) if n in ML_BASE else run_deep(n, task, 0, hp=BEST_HP[n], tag=tag, tr=tr_, va=va_, te=te_, chunks=chs, Xa=Xx)
        out[n] = {k: r["metrics"][k] for k in ("accuracy", "f1_macro", "mcc", "roc_auc", "pr_auc", "fpr", "fnr") if k in r["metrics"]}
    return pd.DataFrame(out).T
xrows = []
for tr_c, te_c, task, drop in [("OVS", "Meta2", "binary", ("U2R",)), ("OVS", "Meta2", "multiclass", ("U2R",)), ("Meta2", "OVS", "binary", ())]:
    r = cross_eval(tr_c, te_c, task, drop); r.insert(0, "direction", f"{tr_c}→{te_c}"); r.insert(1, "task", task); xrows.append(r)
xdf = pd.concat(xrows); display(xdf.round(4)); xdf.to_csv(f"{RES}/metrics/cross_capture_evaluation.csv")
fig, ax = plt.subplots(figsize=(13, 4)); xdf.reset_index().rename(columns={"index": "model"}).assign(cfg=lambda d: d.direction + " / " + d.task).pivot(index="model", columns="cfg", values="f1_macro").plot(kind="bar", ax=ax); ax.set_title("Cross-capture generalisation: macro-F1 (seed 0)"); plt.xticks(rotation=30, ha="right"); savefig("cross_capture")
""")
M("""
# SECTION 28 — Robustness Evaluation
Trained **seed-0** models are evaluated, without retraining, on perturbed copies of the **test** flows. Perturbations are *feature-level, offline transformations of recorded flows* (`src/evaluation/robustness.py`): packet loss (counts/bytes/rates × (1-p)), added latency (IATs/duration + δ), traffic load (rates × k), bandwidth cap, Gaussian feature noise (in standardised units), missing features (zeroed = mean-imputed), and test-set class imbalance. They approximate — not replace — packet-level emulation.
""")
C("""
from sklearn.metrics import f1_score
def load_model(name, task, seed=0):
    r = RUNS[(name, f"{task}_seed{seed}")]; mk, fk = r["hp"]; C = ncls(task)
    m = GCTNetwork(NODE_DIM, NF, C, **mk) if name == "GCTNetwork" else TAB_FACTORY[name](C, mk)
    m.load_state_dict(torch.load(ckpt_path(name, f"{task}_seed{seed}"))); m.eval(); return m
def predict_any(name, m, Xa, C):
    if name == "GCTNetwork":
        Pall, _ = predict_graph(m, [c for c in build_chunks(df, Xa) if c["split"] == 2], y, len(df), C); return Pall[TE]
    return predict_proba(m, Xa[TE])
raw_te = df.loc[TE, feats]
def X_from_raw(raw_pert):
    Xp = X.copy(); Xp[TE] = pre.transform(raw_pert); return Xp
def robust_curve(task, perturb, levels, names=DEEP):
    lab = labels(task)[TE]; C = ncls(task); rows = []
    for n in names:
        m = load_model(n, task)
        for lv in levels:
            Xp = perturb(lv); P = predict_any(n, m, Xp, C)
            rows.append(dict(model=n, level=lv, f1_macro=f1_score(lab, P.argmax(1), average="macro", zero_division=0), accuracy=float((P.argmax(1) == lab).mean())))
    return pd.DataFrame(rows)
TASK_R = "multiclass"
PERT = {
 "packet_loss": ([0, .02, .05, .1, .2, .3], lambda p: X_from_raw(RB.packet_loss(raw_te, p))),
 "latency_ms":  ([0, 10, 50, 100, 250, 500], lambda d: X_from_raw(RB.latency(raw_te, d))),
 "traffic_load_x": ([.25, .5, 1, 2, 4, 8], lambda k: X_from_raw(RB.traffic_load(raw_te, k))),
 "bandwidth_cap_Bps": ([1e9, 1e6, 3e5, 1e5, 3e4, 1e4], lambda b: X_from_raw(RB.bandwidth_cap(raw_te, b))),
 "gaussian_noise_sigma": ([0, .1, .25, .5, 1, 2], lambda sg: (lambda Z: np.where(np.isin(np.arange(len(X))[:, None], TE), Z, X))(RB.gaussian_noise(X, sg))),
 "missing_feature_frac": ([0, .1, .2, .3, .5, .7], lambda f: (lambda Z: np.where(np.isin(np.arange(len(X))[:, None], TE), Z, X))(RB.missing_features(X, f))),
}
ROB = {}
for pn, (lv, fn) in PERT.items():
    ROB[pn] = robust_curve(TASK_R, fn, lv); ROB[pn].to_csv(f"{RES}/robustness/{pn}_{TASK_R}.csv", index=False)
fig, axs = plt.subplots(2, 3, figsize=(17, 8))
for a, (pn, d) in zip(axs.ravel(), ROB.items()):
    for n in DEEP: q = d[d.model == n]; a.plot(range(len(q)), q.f1_macro, marker="o", label=n)
    a.set_xticks(range(len(d.level.unique()))); a.set_xticklabels([f"{v:g}" for v in d.level.unique()]); a.set_title(pn); a.set_ylabel("macro-F1")
axs[0, 0].legend(fontsize=8); plt.tight_layout(); savefig("robustness_curves")
""")
C("""
# class-imbalance robustness (binary): keep all Normal test flows, subsample attacks to a target attack share
rng = np.random.RandomState(0); lab = yb[TE]; rows = []
for share in (0.5, 0.2, 0.05, 0.01):
    nn_ = (lab == 0).sum(); na = int(nn_ * share / (1 - share)); ia = rng.choice(np.where(lab == 1)[0], min(na, (lab == 1).sum()), replace=False)
    idx = np.concatenate([np.where(lab == 0)[0], ia])
    for n in DEEP + ["XGBoost", "LightGBM"]:
        P = RUNS[(n, "binary_seed0")]["P"][idx]; l = lab[idx]; pr = P.argmax(1)
        from sklearn.metrics import precision_score, recall_score, average_precision_score
        rows.append(dict(attack_share=share, model=n, precision_attack=precision_score(l, pr, zero_division=0), recall_attack=recall_score(l, pr, zero_division=0), pr_auc=average_precision_score(l, P[:, 1]), fpr=float(((pr == 1) & (l == 0)).sum() / max((l == 0).sum(), 1))))
imb = pd.DataFrame(rows); display(imb.pivot(index="model", columns="attack_share", values="precision_attack").round(4)); imb.to_csv(f"{RES}/robustness/class_imbalance_binary.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); sns.lineplot(data=imb, x="attack_share", y="precision_attack", hue="model", marker="o", ax=ax[0]); ax[0].set_xscale("log"); sns.lineplot(data=imb, x="attack_share", y="pr_auc", hue="model", marker="o", ax=ax[1], legend=False); ax[1].set_xscale("log"); ax[0].set_title("Attack precision vs attack prevalence"); ax[1].set_title("PR-AUC vs prevalence"); savefig("robustness_imbalance")
""")
M("""
# SECTION 29 — Computational Efficiency
CPU-only measurements on this machine (see `environment.json`). Latency = median wall-clock of a forward pass; GCTNetwork latency is per 256-flow graph chunk (4 snapshots), shown also per flow.
""")
C("""
import io
try: import psutil; proc = psutil.Process()
except Exception: proc = None
def lat(fn, reps=30): 
    ts = []
    for _ in range(reps): t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
rows = []
for n in DEEP:
    m = load_model(n, "multiclass"); info = RUNS[(n, "multiclass_seed0")]["info"]; rss0 = proc.memory_info().rss if proc else 0
    if n == "GCTNetwork":
        from src.preprocessing.graphs import collate
        ch = CH[2][:8]; seq, N = collate(ch[:1])
        with torch.no_grad():
            t1 = lat(lambda: m(seq, N)); seqb, Nb = collate(ch); tb = lat(lambda: m(seqb, Nb), 10); nfl = sum(len(g["flow"]) for g in seqb); nf1 = sum(len(g["flow"]) for g in seq)
        l1, thr = t1 / nf1 * 1e3, nfl / tb
    else:
        x1 = torch.from_numpy(X[TE[:1]]); xb = torch.from_numpy(X[TE[:2048]])
        with torch.no_grad(): l1 = lat(lambda: m(x1), 50) * 1e3; thr = len(xb) / lat(lambda: m(xb), 10)
    rows.append(dict(model=n, params=info["params"], ckpt_MB=info["ckpt_bytes"] / 2**20, train_time_s=np.mean([RUNS[(n, f"multiclass_seed{k}")]["info"]["train_time_s"] for k in CFG["seeds"]]),
                     epochs=np.mean([RUNS[(n, f"multiclass_seed{k}")]["info"]["epochs_run"] for k in CFG["seeds"]]), latency_ms_per_flow=l1, throughput_flows_per_s=thr,
                     rss_delta_MB=((proc.memory_info().rss - rss0) / 2**20) if proc else np.nan))
eff = pd.DataFrame(rows).set_index("model"); display(eff.round(4)); eff.to_csv(f"{RES}/metrics/computational_efficiency.csv")
fig, axs = plt.subplots(1, 4, figsize=(18, 3.8))
for a, c in zip(axs, ["params", "train_time_s", "latency_ms_per_flow", "throughput_flows_per_s"]): eff[c].plot(kind="bar", ax=a, color="C0"); a.set_title(c); a.set_yscale("log")
plt.tight_layout(); savefig("efficiency")
""")
M("""
# SECTION 30 — Explainability
Integrated Gradients (24 steps, zero = training-mean baseline), SHAP (KernelExplainer on the binary HybridAttentionNet, small sample — approximate), permutation importance (drop in macro-F1 on test), and a **faithfulness check of attention**: rank agreement (Spearman) between mean attention weight per feature position and mean |IG|. Attention is *not* assumed to be an explanation.
""")
C("""
from scipy.stats import spearmanr
att_models = ["HybridAttentionNet", "FT-Transformer", "Trans-KAN"]; ig_imp = {}
rng = np.random.RandomState(0); sel_te = rng.choice(TE, min(600, len(TE)), replace=False)
for n in att_models:
    m = load_model(n, "multiclass"); xs = X[sel_te]; tgt = predict_proba(m, xs).argmax(1)
    ig_imp[n] = pd.Series(np.abs(integrated_gradients(m, xs, tgt)).mean(0), index=pre.keep)
igdf = pd.DataFrame(ig_imp); igdf.to_csv(f"{RES}/metrics/integrated_gradients_importance.csv")
top = igdf.mean(1).sort_values(ascending=False).head(15).index
fig, ax = plt.subplots(figsize=(11, 5)); (igdf.loc[top] / igdf.sum()).iloc[::-1].plot(kind="barh", ax=ax); ax.set_title("Integrated Gradients: normalised mean |attribution| (top-15 by mean)"); savefig("explain_integrated_gradients")
# attention faithfulness (BiLSTM attention is over feature positions)
mh = load_model("HybridAttentionNet", "multiclass"); _ = mh(torch.from_numpy(X[sel_te])); att = pd.Series(mh.last_att.mean(0).numpy(), index=pre.keep)
rho, pv = spearmanr(att.values, igdf["HybridAttentionNet"].values); print(f"attention vs |IG| Spearman rho={rho:.3f} (p={pv:.3g}) -> {'weak/moderate' if abs(rho) < .6 else 'strong'} agreement")
fig, ax = plt.subplots(1, 2, figsize=(14, 4)); att.sort_values(ascending=False).head(15)[::-1].plot(kind="barh", ax=ax[0]); ax[0].set_title("Mean BiLSTM attention weight (top 15)"); ax[1].scatter(att.values, igdf["HybridAttentionNet"].values, s=14); ax[1].set_xlabel("attention"); ax[1].set_ylabel("mean |IG|"); ax[1].set_title(f"Attention vs IG (rho={rho:.2f})"); savefig("explain_attention_faithfulness")
""")
C("""
import shap
mb = load_model("HybridAttentionNet", "binary"); f_att = lambda A: predict_proba(mb, A.astype("float32"))[:, 1]
bg = X[TR][np.random.RandomState(0).choice(len(TR), 40, replace=False)]; ex = X[sel_te][:CFG["shap_n"]]
sv = shap.KernelExplainer(f_att, bg).shap_values(ex, nsamples=100, silent=True)
plt.figure(); shap.summary_plot(sv, ex, feature_names=pre.keep, show=False, max_display=15); plt.title("SHAP summary: HybridAttentionNet (binary, attack probability)"); savefig("explain_shap_summary", plt.gcf())
pd.DataFrame({"feature": pre.keep, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False).to_csv(f"{RES}/metrics/shap_importance_binary.csv", index=False)
""")
C("""
mm = load_model(BEST if BEST != "GCTNetwork" else "HybridAttentionNet", "multiclass"); bn = BEST if BEST != "GCTNetwork" else "HybridAttentionNet"
sub = rng.choice(TE, min(3000, len(TE)), replace=False)
pi = permutation_importance(lambda A: predict_proba(mm, A).argmax(1), X[sub], y[sub], lambda a, b: f1_score(a, b, average="macro", zero_division=0), n_rep=1 if MODE == "smoke" else 2)
pis = pd.Series(pi, index=pre.keep).sort_values(ascending=False); display(pis.head(10).round(4).to_frame("macro-F1 drop")); pis.to_csv(f"{RES}/metrics/permutation_importance_{bn}.csv")
fig, ax = plt.subplots(figsize=(9, 5)); pis.head(15)[::-1].plot(kind="barh", ax=ax); ax.set_title(f"Permutation importance ({bn}, multiclass)"); savefig("explain_permutation")
# single-flow explanation example (IG, class predicted for one DoS test flow)
i = TE[np.where(y[TE] == cidx["DoS"])[0][0]]; mt = load_model("HybridAttentionNet", "multiclass"); tg = predict_proba(mt, X[i:i + 1]).argmax(1)
a = pd.Series(integrated_gradients(mt, X[i:i + 1], tg)[0], index=pre.keep); fig, ax = plt.subplots(figsize=(9, 4)); a.reindex(a.abs().sort_values(ascending=False).head(10).index)[::-1].plot(kind="barh", ax=ax, color=["C3" if v < 0 else "C0" for v in a.reindex(a.abs().sort_values(ascending=False).head(10).index)[::-1]]); ax.set_title(f"IG explanation, one test flow (true DoS, predicted {classes[tg[0]]})"); savefig("explain_single_flow")
""")
M("""
# SECTION 31 — Bangladesh-Contextualised Evaluation
**Status and honesty statement.** (1) No authentic public Bangladesh SDN/ISP flow dataset was identified (see `research/dataset_investigation.md`); InSDN is **not** Bangladesh-specific. (2) The Mininet/OVS/Ryu simulation is **prepared** under `sdn_integration/` but **was not executed** (Mininet needs Linux; this workspace is Windows) — no Mininet-generated results exist. (3) What follows is a **profile-based perturbation study**: the offline degradations of Section 28 combined into three *illustrative, assumed* profiles. The parameter values below are **assumptions, not Bangladeshi ISP measurements**, and results must not be described as real Bangladesh network performance.
""")
C("""
prof_tbl = pd.DataFrame(RB.PROFILES).T; display(prof_tbl)
rows = []
for task in ("binary", "multiclass"):
    lab = labels(task)[TE]
    for n in DEEP:
        m = load_model(n, task)
        for pn, pf in [("clean (no perturbation)", None)] + list(RB.PROFILES.items()):
            Xp = X if pf is None else X_from_raw(RB.apply_profile(raw_te, pf)); P = predict_any(n, m, Xp, ncls(task))
            rows.append(dict(task=task, model=n, profile=pn, f1_macro=f1_score(lab, P.argmax(1), average="macro", zero_division=0), accuracy=float((P.argmax(1) == lab).mean())))
bd = pd.DataFrame(rows); display(bd.pivot_table(index=["task", "model"], columns="profile", values="f1_macro").round(4)); bd.to_csv(f"{RES}/robustness/bangladesh_profiles_perturbation.csv", index=False); prof_tbl.to_csv(f"{RES}/robustness/profile_parameters_ASSUMED.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for a, task in zip(ax, ("binary", "multiclass")): sns.barplot(data=bd[bd.task == task], x="profile", y="f1_macro", hue="model", ax=a); a.set_title(f"{task}: macro-F1 under ASSUMED condition profiles"); a.tick_params(axis="x", rotation=15)
savefig("bangladesh_profiles")
""")
M("# SECTION 32 — Final Model Comparison")
C("""
final = pd.DataFrame({
  "binary_F1m": TB.f1_macro_mean, "binary_acc": TB.accuracy_mean, "multi_F1m": TM.f1_macro_mean, "multi_acc": TM.accuracy_mean, "multi_MCC": TM.mcc_mean}).loc[ALL]
final = final.join(eff[["params", "train_time_s", "latency_ms_per_flow", "throughput_flows_per_s"]]); display(final.round(4)); final.to_csv(f"{RES}/metrics/final_model_comparison.csv")
fig, ax = plt.subplots(figsize=(8, 5)); e = final.loc[DEEP]; ax.scatter(e.latency_ms_per_flow, e.multi_F1m, s=np.sqrt(e.params) * 2)
for n, r in e.iterrows(): ax.annotate(n, (r.latency_ms_per_flow, r.multi_F1m), fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("latency (ms/flow, CPU)"); ax.set_ylabel("multiclass macro-F1"); ax.set_title("Accuracy-efficiency trade-off (bubble ~ parameters)"); savefig("tradeoff")
""")
M("# SECTION 33 — Research Findings *(text generated from the computed tables)*")
C("""
bm = final.multi_F1m; best_deep = bm.loc[DEEP].idxmax(); best_all = bm.idxmax()
lines = [f"- Best deep model (multiclass macro-F1): **{best_deep}** = {bm[best_deep]:.4f}; best overall: **{best_all}** = {bm[best_all]:.4f}.",
         f"- Binary macro-F1 range across the four deep models: {final.loc[DEEP,'binary_F1m'].min():.4f}–{final.loc[DEEP,'binary_F1m'].max():.4f}.",
         f"- Cross-capture macro-F1 (OVS→Meta2, multiclass), deep models: " + ", ".join(f"{n} {xdf[(xdf.direction=='OVS→Meta2')&(xdf.task=='multiclass')].loc[n,'f1_macro']:.3f}" for n in DEEP) + ".",
         f"- Largest ablation drop (HybridAttentionNet, macro-F1): {ab_sum.loc[[k for k in ab_sum.index if k.startswith('w/o')]].f1m_mean.sub(ab_sum.loc['full','f1m_mean']).idxmin()} ({ab_sum.loc[[k for k in ab_sum.index if k.startswith('w/o')]].f1m_mean.sub(ab_sum.loc['full','f1m_mean']).min():+.4f}).",
         f"- Attention-vs-IG rank agreement (Spearman): {rho:.2f}."]
display(Markdown("\\n".join(lines))); open(f"{RES}/reports/findings_auto.md", "w", encoding="utf8").write("\\n".join(lines))
""")
M("""
**Interpretation caveats that apply to every result above.**
1. Binary/multiclass scores are on a *session-blocked chronological split of de-duplicated InSDN flows*; they are high-quality-capture, lab-traffic numbers, not field performance.
2. Rare classes (U2R 3 test flows, BOTNET 25, Web-Attack 27, DDoS 160 after de-duplication) have unstable per-class estimates; macro metrics move noticeably with them.
3. Only 3 seeds: seed-based intervals are wide; McNemar tests are on one trained model per architecture.
4. GCTNetwork exploits IP topology and session-homogeneous windows; its advantage (or lack of it) is conditional on this dataset's capture structure.
5. Robustness/Bangladesh results are offline feature perturbations with assumed parameters.
""")
M("# SECTION 34 — Conclusion")
C("""
display(Markdown(f\"\"\"All four required architectures were implemented in this notebook, trained under one protocol and evaluated on an independent, leakage-controlled test split.
The strongest deep model by multiclass macro-F1 is **{best_deep}** ({bm[best_deep]:.4f}); the strongest model overall is **{best_all}** ({bm[best_all]:.4f}). Differences should be read together with the confidence intervals and McNemar tests in Section 25,
the cross-capture drop in Section 27 and the robustness curves in Section 28. See the thesis (Chapter 6) for the discussion, and the limitations above for what these numbers do **not** show.\"\"\"))
""")
M("# SECTION 35 — Export Models and Preprocessing Artifacts")
C("""
import shutil, yaml
EXP = f"{ROOT}/saved_models" + ("" if MODE == "full" else "/_smoke")
os.makedirs(EXP, exist_ok=True)
for n in DEEP:
    d = f"{EXP}/{CK[n]}" + ("" if MODE == "full" else ""); os.makedirs(d, exist_ok=True)
    for task in ("binary", "multiclass"):
        sd = max(CFG["seeds"], key=lambda k: RUNS[(n, f"{task}_seed{k}")]["info"]["best_val_f1"])   # best by VALIDATION F1 (not test)
        shutil.copy(ckpt_path(n, f"{task}_seed{sd}"), f"{d}/{task}.pt")
        json.dump(dict(model=n, task=task, seed=sd, hp=RUNS[(n, f"{task}_seed{sd}")]["hp"], n_features=NF, node_dim=NODE_DIM, n_classes=ncls(task), classes=["Normal", "Attack"] if task == "binary" else classes,
                       params=RUNS[(n, f"{task}_seed{sd}")]["info"]["params"], val_f1_macro=RUNS[(n, f"{task}_seed{sd}")]["info"]["best_val_f1"], test_metrics=RUNS[(n, f"{task}_seed{sd}")]["metrics"], mode=MODE),
                  open(f"{d}/{task}_meta.json", "w"), indent=1, default=float)
open(f"{EXP}/preprocessor.json", "w").write(pre.to_json()); json.dump(dict(classes=classes, features=pre.keep, mode=MODE, block=BLOCK), open(f"{EXP}/schema.json", "w"), indent=1)
df.groupby("Label")[pre.keep].median().to_csv(f"{EXP}/class_medians.csv")
yaml.safe_dump(dict(mode=MODE, seeds=CFG["seeds"], epochs=CFG["epochs"], cap_per_class=CFG["cap"], block=BLOCK, split="chronological 70/15/15 within (capture,class) sessions", best_hp={k: [v[0], v[1]] for k, v in BEST_HP.items()}), open(f"{RES}/metrics/experiment_config_used.yaml", "w"))

# analytics bundle consumed by the web app (/api/metrics): real notebook results only
def _thin(a, k=200): a = np.asarray(a); return a[np.linspace(0, len(a) - 1, min(k, len(a))).astype(int)].round(5).tolist()
bundle = dict(mode=MODE, classes=classes, comparison=[dict(model=n, **{c: (None if pd.isna(v) else float(v)) for c, v in r.items()}) for n, r in final.iterrows()], models={})
for n in DEEP:
    for task in ("binary", "multiclass"):
        sd = json.load(open(f"{EXP}/{CK[n]}/{task}_meta.json"))["seed"]; r = RUNS[(n, f"{task}_seed{sd}")]; e = dict(seed=sd, metrics={k: float(v) for k, v in r["metrics"].items()}, confusion_matrix=r["cm"].tolist())
        if task == "binary":
            f_, t_, _ = roc_curve(yb[TE], r["P"][:, 1]); p_, r_, _ = precision_recall_curve(yb[TE], r["P"][:, 1])
            e.update(roc=dict(fpr=_thin(f_), tpr=_thin(t_)), pr=dict(precision=_thin(p_), recall=_thin(r_)))
        bundle["models"][f"{n}|{task}"] = e
bundle["feature_importance_integrated_gradients"] = {k: v.sort_values(ascending=False).head(15).round(5).to_dict() for k, v in igdf.items()}
bundle["feature_importance_permutation"] = pis.head(15).round(5).to_dict(); bundle["ablation"] = json.loads(ab_sum.reset_index().to_json(orient="records"))
bundle["cross_capture"] = json.loads(xdf.reset_index().rename(columns={"index": "model"}).to_json(orient="records"))
json.dump(bundle, open(f"{RES}/metrics/analytics_bundle.json", "w"), default=float)
print("exported ->", EXP, os.listdir(EXP))
""")