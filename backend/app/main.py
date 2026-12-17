import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # make `src` importable
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .config import CORS_ORIGINS
from ..database.db import init_db
from ..routes.api import router

app = FastAPI(title="SDN DDoS Detection & Monitoring System", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
init_db(); app.include_router(router)
