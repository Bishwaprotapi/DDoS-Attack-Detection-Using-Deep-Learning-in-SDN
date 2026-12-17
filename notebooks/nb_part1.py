M("""
# SECTION 00 — Google Colab / local setup
**Colab:** (1) zip this project folder (it must contain `src/`, `InSDN_DatasetCSV/`, `backend/`, `frontend/`, `tests/`) and upload it to Google Drive as `SDN-DDoS-Detection.zip` (or edit `PROJECT_ZIP`); (2) *Runtime ▸ Change runtime type ▸ T4 GPU* (optional — CPU also works); (3) *Run all*. Set `SDN_MODE` to `smoke` for a ~25-minute pipeline check, `full` for the real experiments.
**Local:** run from the project root or from `notebooks/`.
""")
C("""
import os, sys, subprocess, glob
os.environ.setdefault("SDN_MODE", "full")      # "smoke" = quick pipeline check (NOT research results); "full" = real experiments
IN_COLAB = "google.colab" in sys.modules
PROJECT_ZIP = "/content/drive/MyDrive/SDN-DDoS-Detection.zip"   # <- change if you uploaded it elsewhere
if IN_COLAB:
    from google.colab import drive; drive.mount("/content/drive")
    if not glob.glob("/content/**/src/preprocessing/data.py", recursive=True):
        subprocess.run(["unzip", "-q", "-o", PROJECT_ZIP, "-d", "/content"], check=True)
    root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/content/**/src/preprocessing/data.py", recursive=True)[0])))
    os.chdir(root); print("project root:", root)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xgboost", "lightgbm", "shap", "plotly", "psutil", "pyyaml", "httpx", "pytest", "fastapi", "uvicorn[standard]", "python-multipart", "sqlalchemy", "reportlab"], check=True)
""")
M("""
# SECTION 01 — Project Introduction
**Thesis:** *DDoS Attack Detection Using Deep Learning in SDN* · **Author:** Bishwaprotap Ray

This single notebook implements, trains and evaluates **four deep-learning architectures** — HybridAttentionNet, FT-Transformer, GCTNetwork and Trans-KAN — on the **InSDN** dataset (Elsayed et al., IEEE Access 2020), together with classical baselines, ablations, a statistical analysis, cross-capture generalisation, offline robustness tests, efficiency measurements and explainability.

**Integrity notes (read first)**
* Every number in this notebook is produced by the cells below; nothing is hard-coded. `SDN_MODE=smoke` runs a tiny pipeline check whose metrics are **not** research results and are written to `results/_smoke/`. Only `SDN_MODE=full` writes to `results/`.
* "HybridAttentionNet" is a **project-defined** architecture (no publication with this name was found); "Trans-KAN" is an **adaptation** of published Transformer+KAN IDS designs. GCTNetwork follows Kalafy et al. (2026). FT-Transformer follows Gorishniy et al. (2021). See `research/model_provenance.md`.
* Bangladesh-contextualised results are **profile-based synthetic perturbations with assumed parameters**, not real ISP measurements and not a Mininet run.
""")
M("""
# SECTION 02 — Research Objectives
1. Build a leakage-aware InSDN pipeline (identifier removal, duplicate removal, chronological session-blocked split, train-only fitting).
2. Implement and compare four architectures under one identical protocol (same split, optimiser family, scheduler, early stopping, class weighting, seeds).
3. Evaluate binary (Normal vs attack) and multiclass (8 InSDN classes) detection with imbalance-aware metrics.
4. Quantify statistical reliability (multi-seed mean ± SD, 95 % CI, McNemar with Holm correction, effect sizes, bootstrap CI).
5. Ablate HybridAttentionNet and GCTNetwork components.
6. Test cross-capture generalisation (OVS ↔ Metasploitable-2 environments).
7. Test robustness to packet loss, latency, load, bandwidth, noise, missing features and class imbalance.
8. Measure computational efficiency and explain predictions (IG, SHAP, permutation importance, attention faithfulness).

**Hypotheses.** H1: deep models match tree ensembles on random-flow metrics but degrade differently under shift. H2: gating/attention components contribute measurably (ablation). H3: topology-aware GCTNetwork benefits from graph context. These are tested, not assumed.
""")
M("""
# SECTION 03 — Dataset Description
**InSDN** (Elsayed, Le-Khac, Jurcut, IEEE Access 8, 2020, doi:10.1109/ACCESS.2020.3022633): flows extracted with CICFlowMeter from traffic in an SDN testbed (ONOS/Mininet/OVS, Metasploitable-2 and OVS-hosted victims). Files used: `Normal_data.csv`, `OVS.csv`, `metasploitable-2.csv` (84 columns). Attack classes found in the labels: DoS, DDoS, Probe, BFA (brute-force), Web-Attack, BOTNET, U2R. **Real-vs-simulated:** InSDN is a lab-generated testbed dataset — it is *not* Bangladesh-specific and not an ISP capture.
""")
M("# SECTION 04 — Library Installation and Imports")
C("""
# !pip install -q torch pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn plotly scipy joblib pyyaml psutil
import os, sys, json, time, pickle, platform, warnings, random
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, sklearn, scipy
import matplotlib; matplotlib.use("Agg") if os.environ.get("SDN_HEADLESS") else None
import matplotlib.pyplot as plt, seaborn as sns, plotly.express as px
from IPython.display import display, Markdown

ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)
from src.preprocessing.data import load_raw, clean, assign_splits, Preprocessor, CLASS_ORDER, ID_COLS
from src.preprocessing.graphs import build_chunks
from src.training.trainer import (DEVICE, set_seed, fit_tabular, fit_graph, predict_proba, predict_graph,
                                  class_weights, cap_per_class)
from src.evaluation.metrics import evaluate
from src.evaluation import stats as S, robustness as RB
from src.explainability.attr import integrated_gradients, permutation_importance
from src.models.baselines import make_baselines

MODE = os.environ.get("SDN_MODE", "full")            # smoke | full
assert MODE in ("smoke", "full")
CFG = dict(
    smoke=dict(epochs=2, seeds=[0], cap=1500, tune_epochs=1, abl_seeds=[0], boot=50, shap_n=12, patience=2),
    full=dict(epochs=14, seeds=[0, 1, 2], cap=10000, tune_epochs=5, abl_seeds=[0, 1, 2], boot=500, shap_n=60, patience=4))[MODE]
RES = os.path.join(ROOT, "results" if MODE == "full" else "results/_smoke")
for d in ["figures", "metrics", "statistical_analysis", "ablation", "robustness", "reports"]:
    os.makedirs(f"{RES}/{d}", exist_ok=True)
DATA_DIR = os.path.join(ROOT, "InSDN_DatasetCSV")
torch.set_num_threads(max(1, (os.cpu_count() or 4)))
SEED0 = 0; set_seed(SEED0)
sns.set_theme(style="whitegrid", context="notebook")

def savefig(name, fig=None):
    (fig or plt.gcf()).savefig(f"{RES}/figures/{name}.png", dpi=150, bbox_inches="tight"); plt.show()

env = dict(mode=MODE, python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
           cores=os.cpu_count(), device=str(DEVICE), cuda=torch.cuda.is_available(),
           torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
           config=CFG, seed0=SEED0)
try:
    import psutil; env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
except Exception: pass
json.dump(env, open(f"{RES}/metrics/environment.json", "w"), indent=1)
print(f"MODE={MODE}  device={DEVICE}  results -> {RES}"); print(env)
""")
M("# SECTION 05 — Dataset Loading")
C("""
raw = load_raw(DATA_DIR)
print(raw.shape); raw.head(3)
""")
M("# SECTION 06 — Dataset Information")
C("""
inv = raw.groupby("capture").agg(rows=("Label", "size"), t_min=("ts", "min"), t_max=("ts", "max"),
                                 n_src_ip=("Src IP", "nunique"), n_dst_ip=("Dst IP", "nunique"))
display(inv)
display(pd.crosstab(raw["Label"], raw["capture"], margins=True))
print("dtypes:", raw.dtypes.value_counts().to_dict())
inv.to_csv(f"{RES}/metrics/dataset_inventory.csv"); pd.crosstab(raw["Label"], raw["capture"]).to_csv(f"{RES}/metrics/class_by_capture_raw.csv")
""")
M("""
# SECTION 07 — Exploratory Data Analysis
Raw (pre-cleaning) EDA. Note the trailing space in the raw label `"DDoS "` was already stripped on load.
""")
C("""
feat_raw = [c for c in raw.columns if c not in ID_COLS + ["Label", "capture", "ts"]]
# 1. class distribution (log scale) per capture
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ct = pd.crosstab(raw["Label"], raw["capture"]); ct.plot(kind="bar", stacked=True, ax=ax[0]); ax[0].set_yscale("log"); ax[0].set_title("Raw class distribution by capture (log)")
raw["Label"].value_counts().plot(kind="pie", ax=ax[1], autopct="%1.1f%%", pctdistance=.85); ax[1].set_ylabel(""); ax[1].set_title("Raw class share")
savefig("eda_01_class_distribution")
px.bar(ct.reset_index().melt("Label"), x="Label", y="value", color="capture", log_y=True, title="Raw class distribution (interactive)").write_html(f"{RES}/figures/eda_01_class_distribution.html")
""")
C("""
# 2. feature distributions: log1p of heavy-tailed features, per class
sel = ["Flow Duration", "Tot Fwd Pkts", "TotLen Fwd Pkts", "Flow Pkts/s", "Flow IAT Mean", "Pkt Len Mean"]
samp = pd.concat([g.sample(min(len(g), 2000), random_state=0) for _, g in raw.groupby("Label")])
fig, axs = plt.subplots(2, 3, figsize=(15, 7))
for a, f in zip(axs.ravel(), sel):
    tmp = samp.assign(v=np.log1p(samp[f].clip(lower=0)))
    sns.violinplot(data=tmp, x="Label", y="v", ax=a, cut=0, inner="quartile", linewidth=.7); a.set_title(f"log1p({f})"); a.tick_params(axis="x", rotation=60); a.set_xlabel("")
plt.tight_layout(); savefig("eda_02_feature_distributions")
""")
C("""
# 3. missing values / infinities, 4. outliers
miss = pd.DataFrame({"nulls": raw[feat_raw].isna().sum(), "inf": np.isinf(raw[feat_raw]).sum(), "negative": (raw[feat_raw] < 0).sum()})
print("total nulls:", int(miss.nulls.sum()), " inf:", int(miss.inf.sum()), " columns with negatives:", int((miss.negative > 0).sum()))
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
miss.query("negative>0").negative.sort_values().plot(kind="barh", ax=ax[0], color="C3"); ax[0].set_title("Negative values per column (artefacts)")
z = (raw[feat_raw].clip(lower=0).apply(np.log1p)); z = (z - z.mean()) / z.std().replace(0, 1)
(z.abs() > 4).mean().sort_values(ascending=False).head(15).plot(kind="barh", ax=ax[1]); ax[1].set_title("Share of |z|>4 outliers (log1p space), top 15")
plt.tight_layout(); savefig("eda_03_missing_outliers")
""")
C("""
# 5. feature relationships, 6. class-wise statistics
s2 = samp.sample(min(len(samp), 6000), random_state=1)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=s2, x=np.log1p(s2["Tot Fwd Pkts"]), y=np.log1p(s2["Flow Duration"].clip(lower=0)), hue="Label", s=8, alpha=.6, ax=ax[0]); ax[0].set_title("Fwd packets vs flow duration")
sns.scatterplot(data=s2, x=np.log1p(s2["Flow Pkts/s"].clip(lower=0)), y=np.log1p(s2["Pkt Len Mean"].clip(lower=0)), hue="Label", s=8, alpha=.6, ax=ax[1], legend=False); ax[1].set_title("Packet rate vs mean packet length")
savefig("eda_05_feature_relationships")
cw = raw.groupby("Label")[sel].median().round(2); display(cw); cw.to_csv(f"{RES}/metrics/classwise_feature_medians.csv")
""")
M("""
# SECTION 08 — Data Quality Assessment
Findings that drive the protocol: (i) identifiers leak the label, (ii) a very large share of rows are feature-identical duplicates, (iii) constant/artefact columns, (iv) each attack class was captured in its own session.
""")
C("""
# (i) identifier leakage: distinct sources per class
ipq = raw.groupby("Label").agg(rows=("Label", "size"), distinct_src_ip=("Src IP", "nunique"), distinct_dst_ip=("Dst IP", "nunique"))
ipq["src_ip_per_flow"] = (ipq.distinct_src_ip / ipq.rows).round(3); display(ipq)
# (ii) duplicates by feature vector
fe = [c for c in raw.columns if c not in ID_COLS + ["Label", "capture", "ts"]]
dq = raw.assign(dup=raw.duplicated(subset=fe + ["Label"])).groupby("Label").agg(rows=("dup", "size"), feature_duplicates=("dup", "sum"))
dq["dup_share"] = (dq.feature_duplicates / dq.rows).round(3); display(dq)
const = [c for c in fe if raw[c].nunique() <= 1]
print("constant columns:", const)
# (iv) session time ranges
sess = raw.groupby(["capture", "Label"]).ts.agg(["min", "max", "count"]); display(sess)
ipq.to_csv(f"{RES}/metrics/quality_identifier_leakage.csv"); dq.to_csv(f"{RES}/metrics/quality_duplicates.csv"); sess.to_csv(f"{RES}/metrics/quality_sessions.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
dq.dup_share.plot(kind="bar", ax=ax[0], color="C1"); ax[0].set_title("Share of feature-identical duplicate rows"); ax[0].set_ylim(0, 1)
ipq.src_ip_per_flow.plot(kind="bar", ax=ax[1], color="C2"); ax[1].set_title("Distinct source IPs per flow (≈1 ⇒ spoofed/unique)")
plt.tight_layout(); savefig("quality_duplicates_identifiers")
""")
M("""
**Interpretation.** DDoS flows use almost one unique (spoofed) source IP per flow, whereas DoS/Probe/BFA come from a handful of fixed hosts — IP columns would let any model memorise the label, so they are excluded from tabular inputs. A large fraction of DDoS (and other) rows are feature-identical; leaving them in would put copies of test rows into training. Both are therefore handled in cleaning/splitting, and the DDoS class shrinks dramatically after de-duplication (see Section 09 table) — a limitation of InSDN itself that must be kept in mind when reading DDoS results.
""")
M("# SECTION 09 — Data Cleaning")
C("""
df, feats, clean_info = clean(raw)
print({k: v for k, v in clean_info.items() if k != "negative_values_clipped"})
print("negative values clipped (col: n):", clean_info["negative_values_clipped"])
after = pd.crosstab(df["Label"], df["capture"]); display(pd.concat([raw.Label.value_counts().rename("raw"), df.Label.value_counts().rename("after_dedup")], axis=1))
json.dump({k: v for k, v in clean_info.items()}, open(f"{RES}/metrics/cleaning_info.json", "w"), indent=1)
""")
M("""
# SECTION 10 — Feature Engineering
Only monotone, label-free, train-statistics-independent transforms are used: negative sentinels → 0, upper clipping at the training 99.9th percentile, `log1p` for heavy tails, then standardisation (Section 15). Identifier columns (`Flow ID, Src/Dst IP, Src/Dst Port, Timestamp`) are **never** model features. GCTNetwork additionally uses IP *only to define graph topology* (nodes/edges), exactly as a graph model must; this is disclosed as a topological advantage/artefact.
""")
M("""
# SECTION 11 — Feature Selection
Train-split-only: remove constant columns and one of each pair with |Pearson r| > 0.95. Mutual information (MI) with the multiclass label is then reported as an *analysis* (it is not used to prune further).
""")
M("# SECTION 14 — Data Splitting *(executed before 11–13 because selection must be fitted on the training split only)*")
C("""
BLOCK = 256   # consecutive flows per block; GCT windows (4 x 64 flows) live inside a block
df = assign_splits(df, block=BLOCK)
df["split_name"] = df["split"].map({0: "train", 1: "val", 2: "test"})
tab = pd.crosstab(df["Label"], df["split_name"])[["train", "val", "test"]]; display(tab)
tab.to_csv(f"{RES}/metrics/split_counts.csv")
fig, ax = plt.subplots(figsize=(9, 4)); (tab.div(tab.sum(1), axis=0)).plot(kind="bar", stacked=True, ax=ax); ax.set_title("Split share per class (chronological blocks within each capture/class session)")
savefig("split_distribution")
""")
M("""
**Splitting protocol.** Each *(capture, class)* session is sorted by `Timestamp`, cut into blocks of 256 consecutive flows, and blocks are assigned chronologically 70 / 15 / 15 % to train / validation / test. Consequences: no flow-level random mixing of adjacent flows, no train-time exposure to the end of a session, and the *same flow set* is used by every model (GCT windows never straddle blocks). **Limitation:** InSDN attacks were captured in separate sessions, so a time-ordered split cannot be made globally (the last decile of a file contains one class); session-blocked splitting is the strictest feasible compromise. Tiny sessions (U2R: 17 flows) fall back to flow-rank splitting and yield very few test samples — their metrics are unreliable and reported as such.
""")
M("# SECTION 15 — Data Scaling *(plus Sections 11–13 executed on the training split)*")
C("""
tr_m = df["split"] == 0
pre = Preprocessor(corr_thr=0.95).fit(df.loc[tr_m, feats])
X = pre.transform(df[feats]); print("features: raw", len(feats), "-> kept", len(pre.keep))
print("dropped by constant/correlation filter:", len(feats) - len(pre.keep))
classes = [c for c in CLASS_ORDER if c in set(df["Label"])]; cidx = {c: i for i, c in enumerate(classes)}
y = df["Label"].map(cidx).values.astype("int64"); yb = (df["Label"] != "Normal").astype("int64").values
s = df["split"].values; NCLS = len(classes); NF = X.shape[1]
print("classes:", classes)
""")
M("# SECTION 11 (cont.) — Feature Selection result")
C("""
from sklearn.feature_selection import mutual_info_classif
sub = cap_per_class(y[s == 0], 4000, 0)
mi = mutual_info_classif(X[s == 0][sub], y[s == 0][sub], random_state=0)
mi_s = pd.Series(mi, index=pre.keep).sort_values(ascending=False); display(mi_s.head(15).round(3).to_frame("MI"))
mi_s.to_csv(f"{RES}/metrics/feature_mutual_information.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 5)); mi_s.head(20)[::-1].plot(kind="barh", ax=ax[0]); ax[0].set_title("Top-20 mutual information (train)")
pd.Series({"raw": len(feats), "after constant+corr filter": len(pre.keep)}).plot(kind="bar", ax=ax[1], color=["C7", "C0"]); ax[1].set_title("Feature count"); plt.tight_layout(); savefig("feature_selection")
pd.Series(pre.keep).to_csv(f"{RES}/metrics/selected_features.csv", index=False, header=["feature"])
""")
M("# SECTION 12 — Correlation Analysis")
C("""
Ztr = pd.DataFrame(X[s == 0], columns=pre.keep)
fig, ax = plt.subplots(1, 2, figsize=(17, 7))
sns.heatmap(df.loc[tr_m, feats].clip(lower=0).apply(np.log1p).loc[:, lambda d: d.nunique() > 1].corr(), cmap="coolwarm", center=0, ax=ax[0], xticklabels=False, yticklabels=False); ax[0].set_title("Before filtering (train)")
sns.heatmap(Ztr.corr(), cmap="coolwarm", center=0, ax=ax[1], xticklabels=False, yticklabels=False); ax[1].set_title("After |r|>0.95 filter (train)")
savefig("correlation_heatmaps")
print("max |r| after filter:", float(Ztr.corr().abs().where(~np.eye(NF, dtype=bool)).max().max()))
""")
M("# SECTION 13 — Label Encoding")
C("""
enc = pd.DataFrame({"class": classes, "index": range(NCLS), "train": [int(((y == i) & (s == 0)).sum()) for i in range(NCLS)]})
display(enc); enc.to_csv(f"{RES}/metrics/label_encoding.csv", index=False)
print("binary: Normal=0, any attack=1 (attack share train: %.3f)" % yb[s == 0].mean())
""")
