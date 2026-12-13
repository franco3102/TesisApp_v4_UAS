"""
features.py — rekayasa fitur runtun waktu tanpa kebocoran
==========================================================
Konvensi BMKG: RR pada tanggal t = curah hujan 24 jam yang diukur pagi hari
tanggal t (periode hari t-1 pagi s.d. hari t pagi). Banjir Denpasar Selatan
umumnya dilaporkan dini hari/pagi, sehingga RR(t) sudah tersedia saat
keputusan pagi hari t (pukul +-08.00 WITA).

Dua mode tugas:
- 'deteksi'  : target y(t) memakai informasi s.d. tanggal t (termasuk RR(t)).
               Kegunaan: peringatan/penanganan pagi hari yang sama.
- 'prakiraan': target y(t+1) memakai informasi yang tersedia pagi hari t.
               Kegunaan: peringatan sehari sebelumnya.

Waktu keputusan pada kedua mode = pagi hari t. Hanya RR(t) yang sudah
tercatat saat itu; variabel cuaca lain (Tavg, RH, ss, ff) dipakai dari t-1.

Seluruh fitur jendela (rolling) memakai data masa lalu saja; tidak ada nilai
dari masa depan relatif terhadap waktu keputusan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HEAVY_RAIN_MM


def build_features(wx: pd.DataFrame) -> pd.DataFrame:
    """Fitur pada waktu keputusan t (semua memakai data <= t)."""
    f = pd.DataFrame(index=wx.index)
    rr = wx["RR"]
    f["RR_t"] = rr
    for k in (1, 2, 3):
        f[f"RR_lag{k}"] = rr.shift(k)
    for w in (3, 7, 14, 30):
        f[f"RR_sum{w}"] = rr.rolling(w, min_periods=max(1, w // 2)).sum()
    f["RR_max3"] = rr.rolling(3, min_periods=2).max()
    f["hari_hujan7"] = (rr >= 1.0).astype(float).where(rr.notna()).rolling(7, min_periods=4).sum()
    # Suhu, kelembapan, penyinaran, dan angin BMKG pada tanggal t merangkum
    # SELURUH hari t, sehingga belum lengkap pada pagi hari t -> pakai nilai t-1.
    for c in ("Tavg", "RH_avg", "ss", "ff_avg", "Tn", "Tx"):
        if c in wx.columns and wx[c].notna().any():
            f[f"{c}_lag1"] = wx[c].shift(1)
    doy = wx.index.dayofyear
    f["musim_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["musim_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f


def build_dataset(wx: pd.DataFrame, labels: pd.DataFrame, target: str = "banjir", mode: str = "deteksi") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Gabungkan fitur dan target sesuai mode. Return (X, y, info_baris)."""
    X = build_features(wx)
    if target == "banjir":
        y_now = labels["banjir"].astype(float)
    elif target == "hujan_lebat":
        y_now = (wx["RR"] >= HEAVY_RAIN_MM).astype(float).where(wx["RR"].notna())
    else:
        raise ValueError("target harus 'banjir' atau 'hujan_lebat'")
    if mode == "deteksi":
        y = y_now
        if target == "hujan_lebat":
            # RR(t) adalah target itu sendiri -> buang fitur yang memuat RR(t)
            X = X.drop(columns=[c for c in X.columns if c in ("RR_t", "RR_max3") or c.startswith("RR_sum") or c == "hari_hujan7"])
    elif mode == "prakiraan":
        y = y_now.shift(-1)                          # target besok; fitur hanya s.d. hari ini
    else:
        raise ValueError("mode harus 'deteksi' atau 'prakiraan'")
    info = pd.DataFrame({"target_date": X.index + (pd.Timedelta(days=1) if mode == "prakiraan" else pd.Timedelta(0))}, index=X.index)
    ok = y.notna()
    return X[ok], y[ok].astype(int), info[ok]
