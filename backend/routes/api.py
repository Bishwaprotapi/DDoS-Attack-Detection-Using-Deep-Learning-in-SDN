import io, json
from datetime import datetime, timezone
import pandas as pd
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import func
from ..app import config
from ..database.db import SessionLocal, Batch, Prediction
from ..services.model_service import get_service, DIRS
from ..services import report_service as rs

router = APIRouter()
def svc():
    s = get_service()
    if not s.ready: raise HTTPException(503, "Model artifacts not found. Run the notebook (SDN_MODE=full) to export saved_models/.")
    return s
def _read_csv(f: UploadFile, nrows=None):
    raw = f.file.read()
    if len(raw) > config.MAX_UPLOAD_MB * 2**20: raise HTTPException(413, f"file larger than {config.MAX_UPLOAD_MB} MB")
    if not (f.filename or "").lower().endswith(".csv"): raise HTTPException(415, "only .csv files are accepted")
    try: return pd.read_csv(io.BytesIO(raw), nrows=nrows)
    except Exception as e: raise HTTPException(400, f"unreadable CSV: {str(e)[:120]}")

@router.get("/health")
def health():
    s = get_service(); return dict(status="ok", models_ready=s.ready, live_sdn_enabled=config.LIVE_SDN_ENABLED, time=datetime.now(timezone.utc).isoformat())

@router.get("/api/models")
def models():
    s = svc(); return dict(models=s.available(), required_features=s.required_columns(), classes=s.schema["classes"],
                          note="Exported models trained on InSDN by the notebook; smoke-mode weights are flagged by 'mode'.")

@router.get("/api/live/status")
def live():
    return dict(enabled=config.LIVE_SDN_ENABLED, detail="Live SDN flow detection is DISABLED. CSV upload is offline detection, not real-time monitoring. Enable only inside an authorised isolated lab (see sdn_integration/README.md).")

@router.post("/api/upload/preview")
def preview(file: UploadFile = File(...)):
    s = svc(); df = _read_csv(file, nrows=5000)
    return dict(validation=s.validate(df), preview=json.loads(df.head(10).to_json(orient="records")), columns=list(df.columns)[:120])

def _persist(db, df_res, source, model, task, filename):
    b = Batch(source=source, model=model, task=task, filename=filename, n_flows=len(df_res), n_attacks=int(df_res.is_attack.sum())); db.add(b); db.flush()
    for r in df_res.head(config.MAX_STORED_FLOWS).itertuples():
        db.add(Prediction(batch_id=b.id, model=model, task=task, row=int(r.row), label=r.label, confidence=float(r.confidence), is_attack=int(r.is_attack), severity=r.severity, probs=r.probs))
    db.commit(); return b.id

@router.post("/api/predict")
def predict(payload: dict):
    s = svc(); model, task = payload.get("model", "HybridAttentionNet"), payload.get("task", "multiclass")
    feats = payload.get("features")
    if model not in DIRS or task not in ("binary", "multiclass") or not isinstance(feats, dict): raise HTTPException(422, "need model, task and features{}")
    df = pd.DataFrame([feats]); v = s.validate(df)
    if not v["ok"]: raise HTTPException(422, dict(error="invalid features", **v))
    if model == "GCTNetwork": raise HTTPException(422, "GCTNetwork needs a graph of flows; use /api/predict/batch with Src IP/Dst IP columns")
    try: res, classes = s.predict(df, model, task)
    except FileNotFoundError as e: raise HTTPException(404, str(e))
    with SessionLocal() as db: bid = _persist(db, res, "single", model, task, None)
    r0 = json.loads(res.iloc[0].to_json()); r0["probs"] = json.loads(r0["probs"]); return dict(batch_id=bid, **r0)

@router.post("/api/predict/batch")
def predict_batch(file: UploadFile = File(...), model: str = Form("HybridAttentionNet"), task: str = Form("multiclass")):
    """model='all' runs the four architectures for comparison (GCTNetwork is skipped if IP columns are missing)."""
    s = svc(); df = _read_csv(file); v = s.validate(df)
    if not v["ok"]: raise HTTPException(422, dict(error="feature validation failed", **v))
    names = list(DIRS) if model == "all" else [model]
    if any(n not in DIRS for n in names) or task not in ("binary", "multiclass"): raise HTTPException(422, "unknown model or task")
    out = {}
    with SessionLocal() as db:
        for n in names:
            try: res, classes = s.predict(df, n, task)
            except (ValueError, FileNotFoundError) as e:
                if model == "all": out[n] = dict(skipped=str(e)); continue
                raise HTTPException(422, str(e))
            bid = _persist(db, res, "csv_upload", n, task, file.filename)
            out[n] = dict(batch_id=bid, n_flows=len(res), n_attacks=int(res.is_attack.sum()), class_counts=res.label.value_counts().to_dict(), mean_confidence=float(res.confidence.mean()),
                          sample=json.loads(res.head(50).drop(columns=["probs"]).to_json(orient="records")))
    return dict(mode="offline CSV detection (not real-time)", results=out)

@router.get("/api/history")
def history(limit: int = Query(100, le=1000), model: str | None = None, only_attacks: bool = False):
    with SessionLocal() as db:
        q = db.query(Prediction).order_by(Prediction.id.desc())
        if model: q = q.filter(Prediction.model == model)
        if only_attacks: q = q.filter(Prediction.is_attack == 1)
        rows = [dict(id=p.id, batch_id=p.batch_id, timestamp=p.created.isoformat(), model=p.model, task=p.task, row=p.row, label=p.label, confidence=p.confidence, severity=p.severity) for p in q.limit(limit)]
        batches = [dict(id=b.id, timestamp=b.created.isoformat(), source=b.source, model=b.model, task=b.task, filename=b.filename, n_flows=b.n_flows, n_attacks=b.n_attacks) for b in db.query(Batch).order_by(Batch.id.desc()).limit(50)]
    return dict(predictions=rows, batches=batches)

@router.get("/api/dashboard")
def dashboard():
    with SessionLocal() as db:
        tot = db.query(func.coalesce(func.sum(Batch.n_flows), 0), func.coalesce(func.sum(Batch.n_attacks), 0), func.count(Batch.id)).one()
        by_label = dict(db.query(Prediction.label, func.count()).group_by(Prediction.label).all())
        by_sev = dict(db.query(Prediction.severity, func.count()).filter(Prediction.is_attack == 1).group_by(Prediction.severity).all())
        alerts = [dict(timestamp=p.created.isoformat(), model=p.model, category=p.label, severity=p.severity, confidence=p.confidence, batch_id=p.batch_id)
                  for p in db.query(Prediction).filter(Prediction.is_attack == 1, Prediction.severity.in_(["critical", "high"])).order_by(Prediction.id.desc()).limit(15)]
    s = get_service()
    return dict(total_flows=int(tot[0]), malicious=int(tot[1]), normal=int(tot[0] - tot[1]), batches=int(tot[2]), by_label=by_label, by_severity=by_sev, recent_alerts=alerts,
                models=[dict(name=m["name"], task=m["task"], loaded=m["loaded"]) for m in s.available()] if s.ready else [], live_sdn_enabled=config.LIVE_SDN_ENABLED,
                note="Counts come from offline CSV/single predictions stored in this database.")

@router.get("/api/metrics")
def metrics():
    f = config.RESULTS_DIR / "metrics" / "analytics_bundle.json"
    if not f.exists(): raise HTTPException(404, "analytics_bundle.json missing - run the notebook export section (SDN_MODE=full)")
    return json.loads(f.read_text())

@router.get("/api/reports/export")
def export(format: str = Query("csv", pattern="^(csv|pdf)$"), kind: str = Query("history", pattern="^(history|comparison)$")):
    if kind == "history":
        h = history(limit=1000)["predictions"]; hdr = ["timestamp", "model", "task", "label", "confidence", "severity", "batch_id", "row"]
        if format == "csv": return Response(rs.to_csv(h, hdr), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=detection_history.csv"})
        body = [hdr] + [[r[k] for k in hdr] for r in h[:200]]; return Response(rs.to_pdf("Detection history", [("Latest predictions (max 200)", body)]), media_type="application/pdf")
    m = metrics()["comparison"]; hdr = list(m[0].keys())
    if format == "csv": return Response(rs.to_csv(m, hdr), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=model_comparison.csv"})
    return Response(rs.to_pdf("Model comparison (InSDN test split)", [("Metrics", [hdr] + [[round(v, 4) if isinstance(v, float) else v for v in r.values()] for r in m]), ("Note", "Offline InSDN test results from the research notebook; see thesis for protocol and limitations.")]), media_type="application/pdf")
