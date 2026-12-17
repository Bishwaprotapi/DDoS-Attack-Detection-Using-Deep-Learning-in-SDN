import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "saved_models"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{ROOT / 'backend' / 'data' / 'sdn_ddos.db'}")
LIVE_SDN_ENABLED = os.environ.get("LIVE_SDN_ENABLED", "false").lower() == "true"   # stays false until an authorised isolated lab exists
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "60"))
MAX_STORED_FLOWS = 2000     # per batch persisted to history
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
