"""
config.py — pengaturan eksperimen UAS Machine Learning (Jalur A)
==================================================================
Submasalah tesis: deteksi/prediksi hari banjir di Kecamatan Denpasar Selatan
berbasis data curah hujan harian stasiun BMKG (data nyata) dan inventaris
kejadian banjir dari sumber terbuka (BPBD, BNPB, berita daring).

Semua angka di sini adalah PENGATURAN, bukan hasil. Hasil hanya berasal dari
output program (folder outputs/).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "uas"
DEFAULT_FLOOD_CSV = DATA_DIR / "banjir_denpasar_selatan_2024_2026.csv"
DEFAULT_BMKG_DIR = DATA_DIR / "bmkg"          # taruh file unduhan BMKG Data Online di sini
DEFAULT_OUT_DIR = ROOT / "outputs" / "uas"

RANDOM_SEED = 42

# Periode penelitian (sesuai proposal: 2024-2026)
PERIOD_START = "2024-01-01"
PERIOD_END = "2026-12-31"   # dipotong otomatis ke tanggal terakhir data BMKG

# Pembagian kronologis (tidak diacak). Tanggal = batas AWAL tiap partisi.
SPLIT_VALID_START = "2025-07-01"
SPLIT_TEST_START = "2026-01-01"

# Kategori hujan harian BMKG (mm/hari): lebat 50-100, sangat lebat 100-150, ekstrem >150
HEAVY_RAIN_MM = 50.0

# Kode khusus BMKG Data Online
BMKG_MISSING_CODES = (8888, 9999)   # 8888 = tidak terukur, 9999 = tidak ada data

# Desa/kelurahan Kecamatan Denpasar Selatan (10)
DESA_DENPASAR_SELATAN = [
    "Sanur", "Sanur Kaja", "Sanur Kauh", "Renon", "Panjer",
    "Sesetan", "Sidakarya", "Pedungan", "Pemogan", "Serangan",
]

# Kolom cuaca BMKG yang dipakai bila tersedia
BMKG_COLUMNS = ["Tn", "Tx", "Tavg", "RH_avg", "RR", "ss", "ff_x", "ff_avg"]
