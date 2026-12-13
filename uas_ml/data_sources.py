"""
data_sources.py — memuat data NYATA
====================================
1. Curah hujan & cuaca harian BMKG Data Online (https://dataonline.bmkg.go.id)
   Format unduhan: file .xlsx per bulan, beberapa baris metadata (ID WMO, nama
   stasiun, lintang, bujur), lalu tabel dengan kolom 'Tanggal', 'Tn', 'Tx',
   'Tavg', 'RH_avg', 'RR', 'ss', 'ff_x', 'ddd_x', 'ff_avg', 'ddd_car'.
   Kode 8888 (tidak terukur) dan 9999 (tidak ada data) diubah menjadi NaN.
   Juga menerima satu file CSV/XLSX gabungan dengan kolom 'Tanggal' + 'RR'.
2. Inventaris kejadian banjir Denpasar Selatan (CSV, satu baris = satu
   desa/kelurahan pada satu tanggal), disusun dari sumber terbuka.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BMKG_COLUMNS, BMKG_MISSING_CODES, DESA_DENPASAR_SELATAN


# ----------------------------------------------------------------- BMKG
def _find_header_row(raw: pd.DataFrame) -> int | None:
    for i in range(min(len(raw), 40)):
        vals = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
        if "tanggal" in vals:
            return i
    return None


def _read_metadata(raw: pd.DataFrame, header_row: int) -> dict:
    meta = {}
    for i in range(header_row):
        cells = [str(v).strip() for v in raw.iloc[i].tolist() if str(v).strip() not in ("", "nan")]
        if len(cells) >= 2:
            key = cells[0].rstrip(":").strip()
            val = cells[-1].lstrip(":").strip()
            meta[key] = val
        elif len(cells) == 1 and ":" in cells[0]:
            k, v = cells[0].split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def read_bmkg_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Baca satu file BMKG (xlsx/xls/csv). Return (data harian, metadata)."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, header=None, dtype=str)
    else:
        raw = pd.read_excel(path, header=None, dtype=str)
    h = _find_header_row(raw)
    if h is None:
        raise ValueError(f"{path.name}: baris judul 'Tanggal' tidak ditemukan")
    meta = _read_metadata(raw, h)
    df = raw.iloc[h + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[h].tolist()]
    df = df.rename(columns={c: "Tanggal" for c in df.columns if c.lower() == "tanggal"})
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], dayfirst=True, errors="coerce")
    df = df[df["Tanggal"].notna()].copy()          # buang baris KETERANGAN di bawah tabel
    keep = ["Tanggal"] + [c for c in BMKG_COLUMNS if c in df.columns]
    df = df[keep]
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False).str.strip()
                              .replace({"-": np.nan, "": np.nan, "nan": np.nan}), errors="coerce")
    df["_src"] = path.name
    return df, meta


def load_bmkg(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Muat satu file atau satu folder berisi file BMKG; gabung & urutkan tanggal.

    Return (df harian berindeks tanggal, info) dengan info berisi jumlah file,
    metadata stasiun, jumlah kode 8888/9999 per kolom, dan duplikat tanggal.
    """
    path = Path(path)
    files = sorted([p for p in path.iterdir() if p.suffix.lower() in (".xlsx", ".xls", ".csv")]) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"Tidak ada file BMKG di {path}")
    parts, metas = [], []
    for f in files:
        d, m = read_bmkg_file(f)
        parts.append(d)
        metas.append(m)
    df = pd.concat(parts, ignore_index=True)
    n_rows_raw = len(df)
    codes = {c: {str(k): int((df[c] == k).sum()) for k in BMKG_MISSING_CODES} for c in df.columns if c not in ("Tanggal", "_src")}
    for c in codes:
        df.loc[df[c].isin(BMKG_MISSING_CODES), c] = np.nan
    dup = int(df.duplicated("Tanggal").sum())
    df = df.sort_values("Tanggal").drop_duplicates("Tanggal", keep="last").set_index("Tanggal")
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    n_missing_dates = len(full.difference(df.index))
    df = df.reindex(full)
    df.index.name = "tanggal"
    stations = sorted({m.get("Nama Stasiun", m.get("NAMA STASIUN", "")) for m in metas} - {""})
    info = {
        "n_files": len(files),
        "files": [f.name for f in files],
        "stasiun": stations,
        "metadata_contoh": metas[0] if metas else {},
        "n_baris_mentah": n_rows_raw,
        "n_tanggal_duplikat_dibuang": dup,
        "n_tanggal_kosong_diisi_NaN": n_missing_dates,
        "kode_khusus_per_kolom": codes,
        "periode": (str(df.index.min().date()), str(df.index.max().date())),
    }
    return df.drop(columns=["_src"], errors="ignore"), info


# ----------------------------------------------------------- Banjir
def load_flood_inventory(path: str | Path) -> pd.DataFrame:
    ev = pd.read_csv(path, parse_dates=["tanggal"])
    ev["desa_kelurahan"] = ev["desa_kelurahan"].str.strip()
    unknown = sorted(set(ev["desa_kelurahan"]) - set(DESA_DENPASAR_SELATAN))
    if unknown:
        raise ValueError(f"Nama desa/kelurahan tidak dikenal: {unknown}")
    return ev


def daily_flood_label(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Label harian: banjir=1 bila >=1 desa/kelurahan Denpasar Selatan dilaporkan banjir."""
    per_day = events.groupby("tanggal")["desa_kelurahan"].nunique()
    lab = pd.DataFrame(index=index)
    lab["n_desa_banjir"] = per_day.reindex(index).fillna(0).astype(int)
    lab["banjir"] = (lab["n_desa_banjir"] > 0).astype(int)
    return lab
