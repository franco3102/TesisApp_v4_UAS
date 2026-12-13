# Eksperimen UAS Machine Learning — Jalur A

**Judul kerja:** Implementasi Awal Machine Learning untuk Deteksi Hari Banjir di Kecamatan Denpasar Selatan Menggunakan Subset Data Hujan BMKG dan Inventaris Kejadian Banjir 2024–2026

Submasalah tesis yang diambil: komponen *bahaya/frekuensi* banjir pada satu kecamatan, yaitu Denpasar Selatan. Tesis lengkapnya memodelkan kerawanan 43 desa/kelurahan.

## Data (hanya data nyata)

| Data | Sumber | Status di folder ini |
|---|---|---|
| Curah hujan **bulanan** Des 2024 – Nov 2026 | BMKG Data Online (Data Iklim Bulanan), Stasiun Geofisika Denpasar (WMO 97232; -8.677, 115.210) | **Ada**: `data/uas/bmkg/DataIklimBulanan_2024-12_2026-11_StaGeof_Denpasar_97232.xlsx` (24 bulan, tanpa kode 8888/9999) |
| Data statis 10 desa/kelurahan Denpasar Selatan: ADMIN_MASTER, DEM_SLOPE, PENDUDUK_BPS, KELURAHAN_SUNGAI, SUNGAI, FASILITAS | Basis data tesis peneliti (DEM_SLOPE = olahan QGIS peneliti dari DEMNAS). Sumber dan catatan verifikasi ada di sheet SUMBER | `data/uas/data_statis_denpasar_selatan.xlsx` |
| Hujan & cuaca harian (opsional, lebih kuat) | BMKG Data Online (Data Harian) | belum ada; kode harian sudah siap bila diunduh |
| Kejadian banjir Denpasar Selatan 2024–2026 | BPBD Prov. Bali, BNPB, berita daring (NusaBali, detikBali, Kompas, Pos Bali, batampena) | `data/uas/banjir_denpasar_selatan_2024_2026.csv`: 22 baris desa-hari, 8 tanggal, lengkap dengan URL sumber |

### Cara mengunduh data BMKG
1. Daftar/masuk di https://dataonline.bmkg.go.id
2. Pilih menu Data Iklim > Data Harian, lalu Jenis Stasiun: UPT, Provinsi Bali, Stasiun Meteorologi I Gusti Ngurah Rai.
3. Centang semua parameter. Batas unduh 1 bulan per proses, jadi unduh per bulan mulai Januari 2024 sampai bulan terakhir yang tersedia.
4. Simpan semua file `.xlsx` ke folder `data/uas/bmkg/`. Nama file bebas.

## Eksperimen yang sudah dijalankan (data bulanan)

`python run_uas.py` otomatis mengenali file Data Iklim Bulanan dan menjalankan `uas_ml/monthly.py`:
- target: bulan banjir Denpasar Selatan (5 dari 24 bulan);
- fitur: hujan bulan ini, bulan lalu, jumlah 2 bulan, musim;
- evaluasi utama: walk-forward, yaitu setiap bulan diprediksi oleh model yang dilatih hanya dengan bulan sebelumnya (uji 2025-06 s.d. 2026-11, 18 bulan, 3 bulan banjir); tambahan: holdout 2026;
- hasil ada di `outputs/uas/banjir_bulanan/`.

## Eksperimen 2: desa x bulan (10 desa x 24 bulan = 240 baris)

`uas_ml/desa_bulan.py` (ikut dijalankan oleh `python run_uas.py`):
- label: desa tercatat banjir pada bulan itu (19 dari 240);
- fitur: hujan bulanan + elevasi rata-rata/minimum, lereng rata-rata, jarak ke sungai;
- penduduk dan fasilitas tidak dijadikan fitur, hanya dipakai sebagai paparan di tabel peringkat desa;
- evaluasi walk-forward: tiap bulan, model dilatih dengan semua desa pada bulan-bulan sebelumnya;
- hasil ada di `outputs/uas/banjir_desa_bulan/` (01–12 + figures), termasuk `03_cek_kewajaran_data_statis.csv` dan `11_peringkat_desa.csv`.

## Menjalankan

```bash
pip install -r requirements.txt   # paket ini berdiri sendiri, tidak memerlukan TesisApp

# Skrip (menghasilkan semua tabel dan gambar ke outputs/uas/<target>_<mode>/)
python run_uas.py --bmkg data/uas/bmkg                                       # target banjir, deteksi pagi hari yang sama
python run_uas.py --bmkg data/uas/bmkg --mode prakiraan                      # banjir besok
python run_uas.py --bmkg data/uas/bmkg --target hujan_lebat --mode prakiraan # hujan lebat besok (>= 50 mm)

# Aplikasi web sederhana (eksperimen bulanan)
streamlit run app_uas.py
```

## Desain singkat

- **Unit data:** hari. **Label:** banjir = 1 bila ada minimal satu desa/kelurahan Denpasar Selatan yang dilaporkan banjir.
- **Waktu keputusan:** pagi hari t. RR(t) BMKG adalah hujan 24 jam yang tercatat pagi hari t. Variabel cuaca lain dipakai dari t-1 karena merangkum satu hari penuh.
- **Fitur:** RR(t), lag RR 1–3 hari, jumlah 3/7/14/30 hari, maksimum 3 hari, jumlah hari hujan 7 hari, cuaca t-1, dan musim (sin/cos hari ke-n). Semua fitur jendela hanya memakai data masa lalu.
- **Split kronologis** (tidak diacak):
  - latih: < 1 Juli 2025;
  - validasi: 1 Juli – 31 Desember 2025;
  - uji: 2026.
- **Baseline:**
  - mayoritas;
  - aturan "hujan ≥ 50 mm" (kategori hujan lebat BMKG);
  - klimatologi bulanan.
- **Model ML:**
  - Regresi Logistik (terstandardisasi);
  - Random Forest;
  - HistGradientBoosting.

  Ketiganya memakai `class_weight` seimbang dan seed 42.
- **Ambang** disetel pada data validasi (F1 maksimum). Model lalu dilatih ulang pada latih+validasi dan diuji **sekali** pada data uji.

## Output (`outputs/uas/<target>_<mode>/`)

| File | Isi | Butir UAS |
|---|---|---|
| `00_run_info.json` | tanggal run, versi Python/library, seed, mesin, file BMKG, fitur | 8, bukti eksperimen |
| `01_ringkasan_data.csv` | asal data, jumlah tersedia vs dipakai, kriteria | 2 |
| `02_nilai_kosong.csv`, `03_statistik_deskriptif_cuaca.csv`, `04_ringkasan_hujan_banjir.csv` | missing values, statistik, kode 8888/9999 | 3 |
| `05_pembagian_data.csv` | jumlah hari dan kasus positif per partisi | 4 |
| `06_metrik_semua_partisi.csv`, `07_metrik_uji.csv` | metrik latih/validasi/uji | 5 |
| `08_prediksi_uji.csv`, `09_contoh_benar_salah_uji.csv` | prediksi harian, contoh benar dan salah | 6 |
| `10_konfigurasi_model.csv` | parameter tiap model | 4, 5 |
| `figures/eda1–4_*.png` | 4 visual EDA (runtun hujan + banjir, bulanan, distribusi per kelas, banjir per desa) | 3 |
| `figures/pipeline.png` | alur pipeline | 4 |
| `figures/hasil1–4_*.png` | confusion matrix, timeline uji, kurva PR, permutation importance | 6 |

## Keterbatasan yang sudah diketahui (wajib dibahas di laporan)

- Inventaris banjir disusun dari berita dan rilis instansi. Banjir kecil yang tidak diberitakan tidak tercatat, jadi ada bias pelaporan dan label 0 belum tentu berarti tidak banjir.
- Hanya 8 tanggal banjir dalam 2024–2026. Data uji (2026) baru memuat 1 tanggal banjir (24 Feb 2026), sehingga metrik uji sangat tidak stabil dan harus dibaca sebagai hasil sementara.
- Satu stasiun hujan (Ngurah Rai, di Kabupaten Badung) mewakili seluruh Denpasar Selatan. Variasi hujan lokal tidak tertangkap.
- Data kejadian resmi BPBD Kota Denpasar belum diperoleh. Bila nanti didapat, cukup ganti CSV inventaris dengan format kolom yang sama.
