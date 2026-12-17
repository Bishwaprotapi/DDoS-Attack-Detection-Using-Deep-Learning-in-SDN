"""Loads exported notebook artifacts and applies the *same* preprocessing (src.preprocessing.data.Preprocessor)."""
import json, threading
import numpy as np, pandas as pd, torch
from ..app.config import MODEL_DIR
from src.preprocessing.data import Preprocessor, assign_splits, ID_COLS
from src.preprocessing.graphs import build_chunks
from src.models.hybrid_attention import HybridAttentionNet
from src.models.ft_transformer import FTTransformer
from src.models.trans_kan import TransKAN
from src.models.gct_network import GCTNetwork
from src.training.trainer import predict_proba, predict_graph

DIRS = {"HybridAttentionNet": "hybrid_attention", "FT-Transformer": "ft_transformer", "GCTNetwork": "gct_network", "Trans-KAN": "trans_kan"}
ATTACK_SEVERITY = {"DDoS": "critical", "DoS": "high", "BOTNET": "high", "U2R": "high", "BFA": "medium", "Web-Attack": "medium", "Probe": "low", "Attack": "high"}

class ModelService:
    def __init__(self):
        self.lock = threading.Lock(); self.cache = {}; self.pre = None; self.schema = None
        p = MODEL_DIR / "preprocessor.json"
        if p.exists():
            self.pre = Preprocessor.from_json(p.read_text()); self.schema = json.loads((MODEL_DIR / "schema.json").read_text())
    @property
    def ready(self): return self.pre is not None
    def required_columns(self): return list(self.pre.keep)
    def meta(self, name, task):
        f = MODEL_DIR / DIRS[name] / f"{task}_meta.json"
        return json.loads(f.read_text()) if f.exists() else None
    def available(self):
        out = []
        for n in DIRS:
            for t in ("binary", "multiclass"):
                m = self.meta(n, t)
                if m: out.append(dict(name=n, task=t, params=m["params"], seed=m["seed"], mode=m.get("mode"), test_metrics={k: m["test_metrics"].get(k) for k in ("accuracy", "f1_macro", "mcc", "roc_auc", "pr_auc")}, classes=m["classes"],
                                      input="CSV flow features" + (" + Src IP/Dst IP (+Timestamp) for graph construction" if n == "GCTNetwork" else ""), loaded=(n, t) in self.cache))
        return out
    def _load(self, name, task):
        with self.lock:
            if (name, task) in self.cache: return self.cache[(name, task)]
            m = self.meta(name, task)
            if m is None: raise FileNotFoundError(f"no exported weights for {name}/{task}")
            mk, _ = m["hp"]; C = m["n_classes"]; nf = m["n_features"]
            net = {"HybridAttentionNet": lambda: HybridAttentionNet(nf, C, **mk), "FT-Transformer": lambda: FTTransformer(nf, C, **mk),
                   "Trans-KAN": lambda: TransKAN(nf, C, **mk), "GCTNetwork": lambda: GCTNetwork(2 * nf + 2, nf, C, **mk)}[name]()
            net.load_state_dict(torch.load(MODEL_DIR / DIRS[name] / f"{task}.pt", map_location="cpu")); net.eval()
            self.cache[(name, task)] = (net, m["classes"]); return self.cache[(name, task)]
    # -------- validation / preprocessing
    @staticmethod
    def normalise(df):
        df = df.copy(); df.columns = [c.strip() for c in df.columns]; return df
    def validate(self, df):
        df = self.normalise(df); req = self.required_columns()
        missing = [c for c in req if c not in df.columns]
        nonnum = [c for c in req if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
        return dict(ok=not missing and not nonnum, missing=missing, non_numeric=nonnum, n_rows=len(df), n_required=len(req),
                    has_graph_columns=all(c in df.columns for c in ("Src IP", "Dst IP")), has_timestamp="Timestamp" in df.columns,
                    identifier_columns_ignored=[c for c in ID_COLS if c in df.columns])
    def transform(self, df):
        df = self.normalise(df); X = df[self.required_columns()].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
        return self.pre.transform(X)
    # -------- prediction
    def predict(self, df, name, task):
        net, classes = self._load(name, task); df = self.normalise(df).reset_index(drop=True); X = self.transform(df)
        with torch.no_grad():
            if name == "GCTNetwork":
                if not all(c in df.columns for c in ("Src IP", "Dst IP")): raise ValueError("GCTNetwork needs 'Src IP' and 'Dst IP' columns to build the flow graph")
                g = df.copy(); g["ts"] = pd.to_datetime(g["Timestamp"], format="mixed", errors="coerce") if "Timestamp" in g else pd.NaT
                g["capture"], g["Label"] = "upload", "unknown"; g = g.sort_values("ts", kind="stable") if g["ts"].notna().all() else g
                g = assign_splits(g.reset_index().rename(columns={"index": "_orig"}), block=256); g["split"] = 2
                Xs = X[g["_orig"].values]; g = g.reset_index(drop=True)
                ch = build_chunks(g, Xs); P = np.zeros((len(g), len(classes)), "float32")
                Pg, _ = predict_graph(net, ch, np.zeros(len(g), "int64"), len(g), len(classes)); out = np.zeros_like(Pg); out[g["_orig"].values] = Pg; P = out
            else:
                P = predict_proba(net, X)
        idx = P.argmax(1); lab = [classes[i] for i in idx]
        res = pd.DataFrame(dict(row=np.arange(len(df)), label=lab, confidence=P.max(1).round(4)))
        res["is_attack"] = (res.label != "Normal").astype(int)
        res["severity"] = [ATTACK_SEVERITY.get(l, "none") if l != "Normal" else "none" for l in res.label]
        res["probs"] = [json.dumps({c: round(float(p), 4) for c, p in zip(classes, row)}) for row in P]
        return res, classes
SERVICE = None
def get_service():
    global SERVICE
    if SERVICE is None: SERVICE = ModelService()
    return SERVICE
