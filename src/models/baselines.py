"""Classical baselines with the same data/capping protocol as the deep models."""
import time, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def make_baselines(C, seed):
    return {
        "LogisticRegression": LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=150, n_jobs=-1, class_weight="balanced_subsample", random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=seed, verbosity=0, tree_method="hist"),
        "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1),
    }
