"""
models.py — baseline dan model ML
==================================
Baseline (non-ML / sederhana):
  - Mayoritas      : selalu memprediksi kelas terbanyak di data latih.
  - Aturan hujan   : 'banjir bila curah hujan >= 50 mm' (kategori hujan lebat BMKG);
                     skor = curah hujan (RR(t) atau RR(t-1) bila RR(t) adalah target).
  - Klimatologi    : peluang = frekuensi kejadian per bulan kalender pada data latih.
Model ML:
  - Regresi Logistik (terstandardisasi, class_weight='balanced')
  - Random Forest     (class_weight='balanced_subsample')
  - HistGradientBoosting (variasi model kedua; menangani nilai kosong bawaan)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import HEAVY_RAIN_MM, RANDOM_SEED


class MajorityBaseline:
    name = "Baseline: mayoritas"
    def fit(self, X, y):
        self.p_ = float(np.mean(y)); self.cls_ = int(self.p_ >= 0.5); return self
    def predict_proba(self, X):
        p = np.full(len(X), self.p_); return np.c_[1 - p, p]
    def predict(self, X, thr=None):
        return np.full(len(X), self.cls_)


class RainRuleBaseline:
    name = "Baseline: aturan hujan >= 50 mm"
    def __init__(self, score_col: str):
        self.score_col = score_col
    def fit(self, X, y): return self
    def score(self, X):
        return X[self.score_col].fillna(0).to_numpy()
    def predict_proba(self, X):
        s = np.clip(self.score(X) / (2 * HEAVY_RAIN_MM), 0, 1)   # skor monoton untuk AUC, bukan peluang terkalibrasi
        return np.c_[1 - s, s]
    def predict(self, X, thr=None):
        return (self.score(X) >= HEAVY_RAIN_MM).astype(int)


class MonthlyClimatologyBaseline:
    name = "Baseline: klimatologi bulanan"
    def __init__(self, dates_index):
        self.dates_index = dates_index           # Series: indeks baris -> tanggal target
    def fit(self, X, y):
        m = self.dates_index.loc[X.index].dt.month
        df = pd.DataFrame({"m": m.values, "y": np.asarray(y)})
        g = df.groupby("m")["y"].agg(["sum", "count"])
        self.rate_ = ((g["sum"] + 0.5) / (g["count"] + 1.0)).to_dict()     # pemulusan Jeffreys
        self.default_ = float((df["y"].sum() + 0.5) / (len(df) + 1.0))
        return self
    def predict_proba(self, X):
        m = self.dates_index.loc[X.index].dt.month
        p = np.array([self.rate_.get(int(v), self.default_) for v in m])
        return np.c_[1 - p, p]
    def predict(self, X, thr=0.5):
        return (self.predict_proba(X)[:, 1] >= thr).astype(int)


def ml_models(seed: int = RANDOM_SEED) -> dict:
    return {
        "Regresi Logistik": Pipeline([
            ("imputasi", SimpleImputer(strategy="median")),
            ("skala", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("imputasi", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                                             class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=10,
            l2_regularization=1.0, class_weight="balanced", random_state=seed),
    }


def model_config_table(seed: int = RANDOM_SEED) -> pd.DataFrame:
    rows = []
    for name, m in ml_models(seed).items():
        est = m.named_steps["model"] if isinstance(m, Pipeline) else m
        params = {k: v for k, v in est.get_params().items() if k in (
            "C", "class_weight", "max_iter", "n_estimators", "min_samples_leaf", "max_features",
            "max_depth", "learning_rate", "l2_regularization", "random_state")}
        steps = " -> ".join(m.named_steps) if isinstance(m, Pipeline) else "model (NaN ditangani bawaan)"
        rows.append({"model": name, "langkah": steps, "parameter": params})
    return pd.DataFrame(rows)
