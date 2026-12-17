"""Offline feature-level perturbations emulating degraded network conditions on *raw* CICFlowMeter-style
features. These are synthetic transformations of recorded flows, NOT packet-level emulation and NOT
measurements. Column names follow InSDN."""
import numpy as np, pandas as pd

TIME_COLS = ["Flow Duration", "Flow IAT Mean", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Max",
             "Fwd IAT Min", "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Max", "Bwd IAT Min"]
PKT_COLS = ["Tot Fwd Pkts", "Tot Bwd Pkts", "Subflow Fwd Pkts", "Subflow Bwd Pkts", "Fwd Act Data Pkts"]
BYTE_COLS = ["TotLen Fwd Pkts", "TotLen Bwd Pkts", "Subflow Fwd Byts", "Subflow Bwd Byts"]
RATE_COLS = ["Flow Byts/s", "Flow Pkts/s", "Fwd Pkts/s", "Bwd Pkts/s"]


def _have(df, cols): return [c for c in cols if c in df.columns]


def packet_loss(df, p, seed=0):
    """Each packet lost independently w.p. p: packet/byte counts and per-second rates scale by (1-p)."""
    d = df.copy(); k = 1 - p
    for c in _have(d, PKT_COLS + BYTE_COLS + RATE_COLS): d[c] = d[c] * k
    return d


def latency(df, delay_ms):
    """Added one-way delay stretches inter-arrival times / duration (µs) by a fixed offset per gap; rates fall."""
    d = df.copy(); add = delay_ms * 1000.0
    for c in _have(d, TIME_COLS):
        d[c] = d[c] + add
    dur = d["Flow Duration"].clip(lower=1)
    old = df["Flow Duration"].clip(lower=1)
    for c in _have(d, RATE_COLS): d[c] = d[c] * old / dur
    return d


def traffic_load(df, factor):
    """Higher offered load compresses timing (rates x factor, IATs / factor)."""
    d = df.copy()
    for c in _have(d, RATE_COLS): d[c] = d[c] * factor
    for c in _have(d, [x for x in TIME_COLS if "IAT" in x]): d[c] = d[c] / factor
    return d


def bandwidth_cap(df, cap_bytes_per_s):
    """Throughput capped by link bandwidth: byte rate limited, duration stretched accordingly."""
    d = df.copy(); r = d["Flow Byts/s"].clip(lower=1e-9); s = np.minimum(1.0, cap_bytes_per_s / r)
    d["Flow Byts/s"] = d["Flow Byts/s"] * s; d["Flow Pkts/s"] = d["Flow Pkts/s"] * s
    d["Fwd Pkts/s"] = d["Fwd Pkts/s"] * s; d["Bwd Pkts/s"] = d["Bwd Pkts/s"] * s
    d["Flow Duration"] = d["Flow Duration"] / s.clip(lower=1e-6)
    return d


def gaussian_noise(Z, sigma, seed=0):
    return (Z + np.random.RandomState(seed).normal(0, sigma, Z.shape)).astype("float32")


def missing_features(Z, frac, seed=0):
    """Randomly zero a fraction of features per flow (== mean imputation in standardised space)."""
    m = np.random.RandomState(seed).rand(*Z.shape) < frac
    return np.where(m, 0.0, Z).astype("float32")


# Assumed illustrative profiles (NOT measured Bangladesh data): loss, added delay ms, load factor, bandwidth cap B/s
PROFILES = {
    "broadband-like":     dict(loss=0.005, delay=20,  load=1.0, bw=None),
    "mobile-like":        dict(loss=0.02,  delay=60,  load=0.7, bw=2.5e5),
    "congested-high-lat": dict(loss=0.05,  delay=150, load=0.5, bw=1.0e5),
}


def apply_profile(df, prof):
    d = packet_loss(df, prof["loss"]); d = latency(d, prof["delay"]); d = traffic_load(d, prof["load"])
    if prof["bw"]: d = bandwidth_cap(d, prof["bw"])
    return d
