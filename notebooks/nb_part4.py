M("""
# SECTION 36 — Visualization Gallery (≥ 100 figures, all computed from the data/results above)
Every figure below is generated from the dataset or from the cached run results of this notebook (nothing is hard-coded). Files are saved to `results/figures/gallery/`. The counter at the end asserts that at least 100 figures were produced.
""")
C("""
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, precision_recall_curve, auc, classification_report
GAL = f"{RES}/figures/gallery"; os.makedirs(GAL, exist_ok=True); NFIG = [0]
def gsave(fig, name):
    NFIG[0] += 1; fig.savefig(f"{GAL}/{NFIG[0]:03d}_{name}.png", dpi=100, bbox_inches="tight"); plt.show(); plt.close(fig)
cls_all = np.array(classes)
rs_ = np.random.RandomState(0); gi = rs_.choice(np.where(s == 0)[0], min(20000, int((s == 0).sum())), replace=False)
GD = pd.DataFrame(X[gi], columns=pre.keep); GD["cls"] = cls_all[y[gi]]
topf = list(mi_s.index[:24]); top15 = topf[:15]; present = [c for c in classes if (GD.cls == c).sum() >= 5]
pal = dict(zip(classes, sns.color_palette("tab10", len(classes))))
# ---- A. EDA gallery (50) -------------------------------------------------------------------------
for f in topf:                                                                  # A1: 24 per-feature violins by class
    fig, ax = plt.subplots(figsize=(7, 3.2)); sns.violinplot(data=GD[GD.cls.isin(present)], x="cls", y=f, order=present, ax=ax, cut=0, linewidth=.6, palette=pal)
    ax.set_title(f"Standardised '{f}' by class"); ax.tick_params(axis="x", rotation=40); ax.set_xlabel(""); gsave(fig, "feature_violin")
for c in present[:8]:                                                           # A2: per-class correlation heatmap
    fig, ax = plt.subplots(figsize=(5.5, 4.6)); sns.heatmap(GD[GD.cls == c][top15].corr(), cmap="coolwarm", center=0, ax=ax, xticklabels=False, yticklabels=False); ax.set_title(f"Correlation of top-15 features: {c}"); gsave(fig, "class_corr")
for c in present[:8]:                                                           # A3: per-class mean profile
    fig, ax = plt.subplots(figsize=(7, 3.2)); GD[GD.cls == c][top15].mean().plot(kind="bar", ax=ax, color=pal[c]); ax.set_title(f"Mean standardised profile, top-15 features: {c}"); ax.tick_params(axis="x", labelsize=6); gsave(fig, "class_profile")
for i in range(10):                                                             # A4: pairwise scatter
    a, b = topf[i], topf[i + 1]; sm = GD.sample(min(4000, len(GD)), random_state=i)
    fig, ax = plt.subplots(figsize=(5.5, 4)); sns.scatterplot(data=sm, x=a, y=b, hue="cls", s=7, alpha=.6, ax=ax, palette=pal); ax.set_title(f"{a} vs {b}"); ax.legend(fontsize=6, markerscale=1.5); gsave(fig, "pair_scatter")
# ---- B. Model-result gallery ----------------------------------------------------------------------
for task in ("binary", "multiclass"):                                           # B1: 8 normalised confusion matrices
    lab_names = ["Normal", "Attack"] if task == "binary" else classes
    for n in DEEP:
        cm = RUNS[(n, f"{task}_seed0")]["cm"]; fig, ax = plt.subplots(figsize=(5.2, 4.4)); sns.heatmap(cm / cm.sum(1, keepdims=True).clip(1), annot=True, fmt=".2f", cmap="Blues", xticklabels=lab_names, yticklabels=lab_names, ax=ax, annot_kws=dict(size=7)); ax.set_title(f"{n} — {task} (row-normalised)"); gsave(fig, "confusion")
ym = y[TE]
for n in DEEP:                                                                  # B2/B3: per-class ROC & PR (8)
    P = RUNS[(n, "multiclass_seed0")]["P"]; fig, ax = plt.subplots(figsize=(5.5, 4.2)); fig2, ax2 = plt.subplots(figsize=(5.5, 4.2))
    for i, c in enumerate(classes):
        if (ym == i).sum() < 2: continue
        f_, t_, _ = roc_curve(ym == i, P[:, i]); ax.plot(f_, t_, label=f"{c} ({auc(f_, t_):.3f})"); p_, r_, _ = precision_recall_curve(ym == i, P[:, i]); ax2.plot(r_, p_, label=c)
    ax.plot([0, 1], [0, 1], "k:"); ax.set_title(f"{n}: per-class ROC (OvR)"); ax.legend(fontsize=6); ax2.set_title(f"{n}: per-class precision–recall"); ax2.legend(fontsize=6); gsave(fig, "roc_per_class"); gsave(fig2, "pr_per_class")
for task in ("binary", "multiclass"):                                           # B4: 8 confidence histograms
    lab = labels(task)[TE]
    for n in DEEP:
        P = RUNS[(n, f"{task}_seed0")]["P"]; ok = P.argmax(1) == lab; fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.hist(P.max(1)[ok], bins=30, alpha=.7, label="correct", density=True); ax.hist(P.max(1)[~ok], bins=30, alpha=.7, label="wrong", density=True); ax.set_title(f"{n} — {task}: confidence"); ax.legend(); gsave(fig, "confidence")
for n in DEEP:                                                                  # B5: 4 calibration curves
    P = RUNS[(n, "binary_seed0")]["P"][:, 1]; fr, mp = calibration_curve(yb[TE], P, n_bins=10, strategy="quantile"); fig, ax = plt.subplots(figsize=(4.6, 4)); ax.plot(mp, fr, "o-"); ax.plot([0, 1], [0, 1], "k:"); ax.set_title(f"{n}: reliability (binary)"); ax.set_xlabel("predicted P(attack)"); ax.set_ylabel("observed"); gsave(fig, "calibration")
for n in DEEP:                                                                  # B6: 4 per-class P/R/F1
    rep = classification_report(ym, RUNS[(n, "multiclass_seed0")]["P"].argmax(1), labels=range(NCLS), target_names=classes, output_dict=True, zero_division=0)
    d_ = pd.DataFrame({c: rep[c] for c in classes}).T[["precision", "recall", "f1-score"]]; fig, ax = plt.subplots(figsize=(7, 3.4)); d_.plot(kind="bar", ax=ax); ax.set_title(f"{n}: per-class precision/recall/F1"); ax.set_ylim(0, 1.05); gsave(fig, "per_class_prf")
for n in DEEP:                                                                  # B7: 4 training-curve panels
    h = pd.DataFrame(RUNS[(n, "multiclass_seed0")]["info"]["history"]); fig, axs = plt.subplots(1, 4, figsize=(15, 3))
    for a_, cols in zip(axs, [["train_loss", "val_loss"], ["train_acc", "val_acc"], ["val_f1_macro"], ["lr"]]):
        for c_ in cols: a_.plot(h.epoch, h[c_], marker="o", ms=3, label=c_)
        a_.legend(fontsize=7)
    axs[3].set_yscale("log"); fig.suptitle(f"{n}: training dynamics"); gsave(fig, "training_curves")
for n in igdf.columns:                                                          # B8: IG per model
    fig, ax = plt.subplots(figsize=(6, 4)); igdf[n].sort_values(ascending=False).head(15)[::-1].plot(kind="barh", ax=ax); ax.set_title(f"{n}: mean |Integrated Gradients|"); gsave(fig, "ig_importance")
for pn, d in ROB.items():                                                       # B9: robustness per perturbation x model (24)
    for n in DEEP:
        q = d[d.model == n]; fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(range(len(q)), q.f1_macro, "o-", label="macro-F1"); ax.plot(range(len(q)), q.accuracy, "s--", label="accuracy")
        ax.set_xticks(range(len(q))); ax.set_xticklabels([f"{v:g}" for v in q.level], fontsize=7); ax.set_title(f"{n}: {pn}"); ax.legend(fontsize=7); gsave(fig, "robustness")
for m_, lab_ in [("accuracy", "accuracy"), ("f1_macro", "macro-F1"), ("f1_weighted", "weighted-F1"), ("mcc", "MCC")]:   # B10: ablation (4)
    fig, ax = plt.subplots(figsize=(7, 3.4)); abl.groupby("variant", sort=False)[m_].mean().plot(kind="barh", ax=ax); ax.set_title(f"Ablation: {lab_} (mean over seeds)"); gsave(fig, "ablation")
for m_ in ("accuracy", "f1_macro", "mcc"):                                      # B11: cross-capture (3)
    fig, ax = plt.subplots(figsize=(8, 3.4)); xdf.reset_index().rename(columns={"index": "model"}).assign(cfg=lambda d: d.direction + "/" + d.task).pivot(index="model", columns="cfg", values=m_).plot(kind="bar", ax=ax); ax.set_title(f"Cross-capture: {m_}"); ax.tick_params(axis="x", rotation=30); gsave(fig, "cross_capture")
for task in ("binary", "multiclass"):                                           # B12: seed spread (2)
    rows_ = [dict(model=n, seed=sd, f1_macro=RUNS[(n, f"{task}_seed{sd}")]["metrics"]["f1_macro"]) for n in ALL for sd in CFG["seeds"] if (n, f"{task}_seed{sd}") in RUNS]
    fig, ax = plt.subplots(figsize=(10, 3.6)); sns.stripplot(data=pd.DataFrame(rows_), x="model", y="f1_macro", ax=ax, size=7); ax.tick_params(axis="x", rotation=40); ax.set_title(f"Seed-wise macro-F1 ({task})"); gsave(fig, "seed_spread")
for c_ in ["params", "train_time_s", "latency_ms_per_flow", "throughput_flows_per_s"]:   # B13: efficiency (4)
    fig, ax = plt.subplots(figsize=(5.5, 3.2)); eff[c_].plot(kind="bar", ax=ax, color="C0"); ax.set_yscale("log"); ax.set_title(c_); gsave(fig, "efficiency")
for task in ("binary", "multiclass"):                                           # B14: profile perturbation (2)
    fig, ax = plt.subplots(figsize=(8, 3.4)); sns.barplot(data=bd[bd.task == task], x="profile", y="f1_macro", hue="model", ax=ax); ax.set_title(f"ASSUMED condition profiles — {task}"); ax.tick_params(axis="x", rotation=15); gsave(fig, "profiles")
print("gallery figures produced:", NFIG[0]); assert NFIG[0] >= 100, f"only {NFIG[0]} gallery figures"
""")
M("# SECTION 37 — Web application check (optional, runs the backend tests and a live local API call)")
C("""
import subprocess, time, urllib.request
env_ = dict(os.environ, MODEL_DIR=EXP, DATABASE_URL=f"sqlite:///{ROOT}/backend/data/colab_test.db")
r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-x"], cwd=ROOT, env=env_, capture_output=True, text=True); print(r.stdout[-700:])
srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--port", "8000"], cwd=ROOT, env=env_, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(8)
try: print(urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10).read().decode())
finally: srv.terminate()
""")
