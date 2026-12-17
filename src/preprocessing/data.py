"""InSDN preprocessing. Single source of truth for notebook, experiments and backend.

Protocol (see PROGRESS.md / thesis Ch.3):
  * identifiers (Flow ID, IPs, ports, Timestamp) are never tabular features (label leakage:
    DDoS flows carry unique spoofed source IPs, attacks come from a few fixed hosts);
  * exact duplicate feature vectors are removed before splitting;
  * every (capture file, class) session is sorted by Timestamp and cut into blocks of
    BLOCK consecutive flows; blocks are assigned chronologically 70/15/15 -> train/val/test.
    The same assignment is used by all models (GCTNetwork windows live inside blocks);
  * all fitting (constant/correlation filters, scaler) uses the training split only.
"""
from __future__ import annotations
import numpy as np, pandas as pd, json
from dataclasses import dataclass, field

FILES = {"Normal_data": "Normal", "OVS": "OVS", "metasploitable-2": "Meta2"}
ID_COLS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"]
CLASS_ORDER = ["Normal", "BFA", "BOTNET", "DDoS", "DoS", "Probe", "U2R", "Web-Attack"]
HEAVY_TAIL_Q = 0.99


def load_raw(root: str, nrows: int | None = None) -> pd.DataFrame:
    parts = []
    for f, cap in FILES.items():
        d = pd.read_csv(f"{root}/{f}.csv", nrows=nrows)
        d.columns = [c.strip() for c in d.columns]
        d["Label"] = d["Label"].str.strip()
        d["capture"] = cap
        d["ts"] = pd.to_datetime(d["Timestamp"], format="mixed")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def clean(df: pd.DataFrame):
    """Replace inf, clip negative durations/IATs to 0 (capture artefacts), drop exact duplicates."""
    feats = [c for c in df.columns if c not in ID_COLS + ["Label", "capture", "ts"]]
    df = df.copy()
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    neg_fix = {c: int((df[c] < 0).sum()) for c in feats if (df[c] < 0).any()}
    df[feats] = df[feats].clip(lower=0)  # negatives are timing/window sentinels in CICFlowMeter
    df[feats] = df[feats].fillna(0)
    n0 = len(df)
    df = df.drop_duplicates(subset=feats + ["Label"]).reset_index(drop=True)
    return df, feats, {"negative_values_clipped": neg_fix, "duplicates_removed": n0 - len(df)}


def assign_splits(df: pd.DataFrame, block: int = 256, frac=(0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Chronological blocked split inside each (capture, label) session. Adds columns
    session, order (rank in session), block, split (0/1/2)."""
    df = df.sort_values(["capture", "Label", "ts"], kind="stable").reset_index(drop=True)
    df["session"] = df["capture"] + "|" + df["Label"]
    df["order"] = df.groupby("session").cumcount()
    df["block"] = df["order"] // block
    nb = df.groupby("session")["block"].transform("max") + 1
    pos = (df["block"] + 0.5) / nb
    df["split"] = np.where(pos < frac[0], 0, np.where(pos < frac[0] + frac[1], 1, 2))
    # tiny sessions (U2R: 17 flows): guarantee every split non-empty by flow rank instead of block
    for s, g in df.groupby("session"):
        if g["split"].nunique() < 3 and len(g) >= 6:
            r = (g["order"] + 0.5) / len(g)
            df.loc[g.index, "split"] = np.where(r < frac[0], 0, np.where(r < frac[0] + frac[1], 1, 2))
    return df


@dataclass
class Preprocessor:
    """Fitted on the training split only; serialisable for the backend."""
    corr_thr: float = 0.95
    keep: list = field(default_factory=list)
    clip_hi: dict = field(default_factory=dict)
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def _tf(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.keep].astype("float64").clip(lower=0)
        X = X.clip(upper=pd.Series(self.clip_hi), axis=1)
        return np.log1p(X.values)

    def fit(self, X: pd.DataFrame):
        X = X.astype("float64").clip(lower=0)
        X = X.loc[:, X.nunique() > 1]
        corr = X.corr().abs()
        up = corr.where(np.triu(np.ones(corr.shape, bool), 1))
        drop = [c for c in up.columns if (up[c] > self.corr_thr).any()]
        self.keep = [c for c in X.columns if c not in drop]
        self.clip_hi = X[self.keep].quantile(0.999).to_dict()
        Z = self._tf(X)
        self.mean_, self.std_ = Z.mean(0), Z.std(0) + 1e-8
        self.dropped_corr_ = drop
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return ((self._tf(X) - self.mean_) / self.std_).astype("float32")

    def to_json(self):
        return json.dumps(dict(keep=self.keep, clip_hi=self.clip_hi, mean=self.mean_.tolist(), std=self.std_.tolist()))

    @classmethod
    def from_json(cls, s):
        o = json.loads(s); p = cls()
        p.keep, p.clip_hi = o["keep"], o["clip_hi"]
        p.mean_, p.std_ = np.array(o["mean"]), np.array(o["std"])
        return p


def build(root: str, block: int = 256, nrows: int | None = None):
    df = load_raw(root, nrows)
    df, feats, info = clean(df)
    df = assign_splits(df, block)
    tr = df["split"] == 0
    pre = Preprocessor().fit(df.loc[tr, feats])
    X = pre.transform(df[feats])
    classes = [c for c in CLASS_ORDER if c in set(df["Label"])]
    y = df["Label"].map({c: i for i, c in enumerate(classes)}).values.astype("int64")
    yb = (df["Label"] != "Normal").astype("int64").values
    info.update(n_features_raw=len(feats), n_features_kept=len(pre.keep), dropped_corr=pre.dropped_corr_)
    return dict(df=df, X=X, y=y, yb=yb, classes=classes, pre=pre, info=info)
