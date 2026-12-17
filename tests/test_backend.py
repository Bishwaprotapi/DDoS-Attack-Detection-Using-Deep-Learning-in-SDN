"""Backend API tests. Uses exported artifacts in MODEL_DIR (set MODEL_DIR=saved_models/_smoke for a pipeline check
without the full experiment; smoke weights are NOT research results)."""
import io, os, sys, pathlib
import pandas as pd, pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("MODEL_DIR", str(ROOT / "saved_models")); os.environ["DATABASE_URL"] = f"sqlite:///{ROOT / 'backend' / 'data' / 'test.db'}"
from fastapi.testclient import TestClient
from backend.app.main import app
client = TestClient(app)
ready = (pathlib.Path(os.environ["MODEL_DIR"]) / "preprocessor.json").exists()
pytestmark = pytest.mark.skipif(not ready, reason="no exported artifacts")

def sample_csv(n=300):
    raw = pd.read_csv(ROOT / "InSDN_DatasetCSV" / "OVS.csv", nrows=n); return raw
def post_csv(df, model="HybridAttentionNet", task="multiclass", name="x.csv"):
    b = io.BytesIO(df.to_csv(index=False).encode()); return client.post("/api/predict/batch", files={"file": (name, b, "text/csv")}, data={"model": model, "task": task})

def test_health(): assert client.get("/health").json()["live_sdn_enabled"] is False
def test_models():
    j = client.get("/api/models").json(); assert {m["name"] for m in j["models"]} >= {"HybridAttentionNet", "FT-Transformer", "GCTNetwork", "Trans-KAN"}
def test_batch_each_model():
    df = sample_csv()
    for m in ["HybridAttentionNet", "FT-Transformer", "Trans-KAN", "GCTNetwork"]:
        r = post_csv(df, m); assert r.status_code == 200, r.text; res = r.json()["results"][m]; assert res["n_flows"] == len(df)
def test_missing_features_rejected():
    r = post_csv(sample_csv().drop(columns=["Flow Duration", "Tot Fwd Pkts"])); assert r.status_code == 422
def test_non_csv_rejected():
    r = client.post("/api/predict/batch", files={"file": ("x.txt", b"a,b", "text/plain")}, data={"model": "HybridAttentionNet", "task": "binary"}); assert r.status_code in (415, 422)
def test_single_predict_and_history():
    row = sample_csv(1).iloc[0].to_dict(); feats = {k: v for k, v in row.items() if isinstance(v, (int, float))}
    r = client.post("/api/predict", json=dict(model="HybridAttentionNet", task="binary", features=feats)); assert r.status_code == 200, r.text
    assert client.get("/api/history").json()["predictions"]
def test_dashboard_and_reports():
    assert client.get("/api/dashboard").json()["total_flows"] >= 1
    assert client.get("/api/reports/export?format=csv&kind=history").status_code == 200
    assert client.get("/api/reports/export?format=pdf&kind=history").content[:4] == b"%PDF"
def test_live_disabled(): assert client.get("/api/live/status").json()["enabled"] is False
