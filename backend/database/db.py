from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime, timezone
from ..app.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}   # PostgreSQL-ready: only the URL changes
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()
def _now(): return datetime.now(timezone.utc)

class Batch(Base):
    __tablename__ = "batches"
    id = Column(Integer, primary_key=True); created = Column(DateTime, default=_now); source = Column(String(32))   # csv_upload | single | live
    model = Column(String(40)); task = Column(String(12)); filename = Column(String(200)); n_flows = Column(Integer); n_attacks = Column(Integer)

class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True); batch_id = Column(Integer, index=True); created = Column(DateTime, default=_now, index=True)
    model = Column(String(40)); task = Column(String(12)); row = Column(Integer); label = Column(String(24)); confidence = Column(Float)
    is_attack = Column(Integer); severity = Column(String(10)); probs = Column(Text)

def init_db():
    import os
    if DATABASE_URL.startswith("sqlite"): os.makedirs(os.path.dirname(DATABASE_URL.replace("sqlite:///", "")), exist_ok=True)
    Base.metadata.create_all(engine)
