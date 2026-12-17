# Chapter 5: Web Application Development
## 5.1 System Requirements
Functional: CSV upload with validation and preview; single-flow and batch prediction with any of the four models; model comparison; prediction history; dashboard; analytics (confusion matrix, ROC, PR, feature importance, comparison); threat alerts with severity; CSV/PDF reports; an About page. Non-functional: runs on CPU, PostgreSQL-ready persistence, explicit separation of offline CSV detection from (disabled) live SDN detection.
## 5.2 System Architecture
React single-page application → FastAPI backend (`backend/app`, `routes`, `services`, `database`) → exported artifacts (`saved_models/`: weights, `preprocessor.json`, `schema.json`) and results bundle (`results/metrics/analytics_bundle.json`) → SQLite (SQLAlchemy; switch to PostgreSQL by changing `DATABASE_URL`).
## 5.3 Frontend Development
Vite + React + Tailwind CSS (dark theme) + Recharts. Pages: Dashboard, Detection, Analytics, Threat monitoring, Reports, About. The frontend builds with `npm run build`.
## 5.4 Backend Development
Endpoints: `GET /health`, `GET /api/models`, `GET /api/dashboard`, `POST /api/predict`, `POST /api/predict/batch`, `GET /api/history`, `GET /api/metrics`, `GET /api/reports/export`, plus `POST /api/upload/preview` and `GET /api/live/status`. Uploads are limited to 60 MB, must be `.csv`, and must contain the required feature columns, otherwise a 422 response lists the missing columns.
## 5.5 Model Integration
`ModelService` loads the exported state dicts and the *same* `Preprocessor` class that the notebook fitted on the training split (identical clipping, log transform and scaling). GCTNetwork requires `Src IP`/`Dst IP` (and uses `Timestamp` order if present) to rebuild flow graphs in blocks of 256 flows; single-flow prediction is therefore refused for GCTNetwork.
## 5.6 Dataset Upload and Prediction
The upload page previews the first rows, validates columns, then runs one model or all four ("compare"). Results report counts per predicted class, mean confidence and a sample of per-flow predictions; up to 2,000 flows per batch are stored in history.
## 5.7 Threat Monitoring
Alerts are stored predictions flagged as attacks; severity is a transparent rule (DDoS→critical, DoS/BOTNET/U2R→high, BFA/Web-Attack→medium, Probe→low), not a learned risk. This is **offline detection**; live SDN monitoring is disabled (`LIVE_SDN_ENABLED=false`) and would require an authorised isolated lab and a flow exporter that reproduces CICFlowMeter-compatible features — OpenFlow counters alone are not sufficient for InSDN-trained models.
## 5.8 Dashboard and Analytics
The dashboard aggregates stored predictions (totals, class distribution, severity, recent alerts, model status). Analytics render the notebook's confusion matrices, ROC/PR curves, comparison table and permutation importances from the exported bundle.
## 5.9 Testing
`tests/test_backend.py` (pytest, FastAPI TestClient) covers health, model listing, batch prediction for all four models, validation failure on missing features, rejection of non-CSV uploads, single prediction, history, dashboard, CSV/PDF export and the disabled live endpoint. Results are reported in Section 4.1 of the completion report. Frontend: production build succeeds; no automated UI tests were written.
## 5.10 System Limitations
Offline only; models are trained on one lab dataset; confidence values are softmax outputs, not calibrated probabilities; no authentication; no pagination beyond limits; SQLite default; Docker files are provided but the image was not built in this environment.
