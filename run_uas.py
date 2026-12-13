"""
run_uas.py — jalankan eksperimen UAS dari terminal
===================================================
Contoh:
  python run_uas.py --bmkg data/uas/bmkg
  python run_uas.py --bmkg data/uas/bmkg --target hujan_lebat --mode prakiraan

--bmkg   : folder berisi file unduhan BMKG Data Online (.xlsx per bulan) atau satu file gabungan
--banjir : CSV inventaris banjir (default: data/uas/banjir_denpasar_selatan_2024_2026.csv)
--target : banjir | hujan_lebat
--mode   : deteksi | prakiraan
"""
import argparse

from uas_ml.config import DEFAULT_BMKG_DIR, DEFAULT_FLOOD_CSV, DEFAULT_OUT_DIR, RANDOM_SEED, SPLIT_TEST_START, SPLIT_VALID_START
from pathlib import Path

from uas_ml.experiment import run
from uas_ml.monthly import is_monthly_bmkg, run_monthly
from uas_ml.desa_bulan import run_desa_bulan
from uas_ml.config import DATA_DIR

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Eksperimen UAS ML - banjir Denpasar Selatan")
    ap.add_argument("--bmkg", default=str(DEFAULT_BMKG_DIR))
    ap.add_argument("--banjir", default=str(DEFAULT_FLOOD_CSV))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--target", default="banjir", choices=["banjir", "hujan_lebat"])
    ap.add_argument("--mode", default="deteksi", choices=["deteksi", "prakiraan"])
    ap.add_argument("--valid-start", default=SPLIT_VALID_START)
    ap.add_argument("--test-start", default=SPLIT_TEST_START)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    a = ap.parse_args()
    src = Path(a.bmkg)
    files = [p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in (".xlsx", ".xls")]
    monthly = [p for p in files if is_monthly_bmkg(p)]
    if monthly:   # unduhan 'Data Iklim Bulanan' -> eksperimen bulanan
        run_monthly(monthly[0], a.banjir, a.out, seed=a.seed)              # 1) kecamatan x bulan
        statis = DATA_DIR / "data_statis_denpasar_selatan.xlsx"
        if statis.exists():                                                 # 2) desa x bulan (hujan + fisik desa)
            run_desa_bulan(monthly[0], statis, a.banjir, a.out, seed=a.seed)
    else:         # unduhan 'Data Harian' -> eksperimen harian
        run(a.bmkg, a.banjir, a.out, a.target, a.mode, a.valid_start, a.test_start, a.seed)
