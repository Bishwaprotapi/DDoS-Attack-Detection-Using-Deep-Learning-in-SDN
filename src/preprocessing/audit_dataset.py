"""Dataset audit for InSDN: inventory, nulls, duplicates, labels, timestamps, leakage cues."""
import json, sys, pandas as pd, numpy as np
root = sys.argv[1]; out = sys.argv[2]
files = {"Normal_data": "Normal", "OVS": "OVS", "metasploitable-2": "Meta2"}
rep = {}
for f in files:
    d = pd.read_csv(f"{root}/{f}.csv")
    d.columns = [c.strip() for c in d.columns]
    num = d.select_dtypes("number").replace([np.inf, -np.inf], np.nan)
    ts = pd.to_datetime(d["Timestamp"], format="mixed", errors="coerce")
    r = dict(rows=len(d), cols=d.shape[1],
             labels={k: int(v) for k, v in d["Label"].str.strip().value_counts().items()},
             nulls=int(d.isna().sum().sum()), inf=int(np.isinf(d.select_dtypes("number")).sum().sum()),
             dup_rows=int(d.duplicated().sum()),
             dup_excl_flowid_ts=int(d.drop(columns=["Flow ID", "Timestamp"]).duplicated().sum()),
             dup_flowid=int(d["Flow ID"].duplicated().sum()),
             const_cols=[c for c in num if num[c].nunique(dropna=True) <= 1],
             ts_min=str(ts.min()), ts_max=str(ts.max()), ts_bad=int(ts.isna().sum()),
             n_src_ip=int(d["Src IP"].nunique()), n_dst_ip=int(d["Dst IP"].nunique()),
             neg_values={c: int((num[c] < 0).sum()) for c in num if (num[c] < 0).sum() > 0},
             protocol=d["Protocol"].value_counts().to_dict())
    # per-label source/dest IPs: leakage cue
    r["label_src_ips"] = {l: g["Src IP"].value_counts().head(3).to_dict() for l, g in d.groupby(d["Label"].str.strip())}
    rep[f] = r
json.dump(rep, open(out, "w"), indent=1, default=str)
for f, r in rep.items():
    print(f, {k: v for k, v in r.items() if k not in ("label_src_ips", "neg_values", "protocol")})
    print("  neg:", r["neg_values"]); print("  protocol:", r["protocol"]); print("  src ips:", r["label_src_ips"])
