"""
app_uas.py — Eksperimen UAS Machine Learning (Jalur A)
==========================================================================
Deteksi/prediksi hari banjir di Kecamatan Denpasar Selatan dari curah hujan
harian BMKG (data nyata) dan inventaris kejadian banjir sumber terbuka.
Halaman ini memanggil modul uas_ml, sama dengan skrip run_uas.py.
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st




from uas_ml.config import DATA_DIR, DEFAULT_BMKG_DIR, DEFAULT_FLOOD_CSV, SPLIT_TEST_START, SPLIT_VALID_START
from uas_ml.data_sources import load_flood_inventory
from uas_ml.experiment import run
from uas_ml.monthly import is_monthly_bmkg, run_monthly
from uas_ml.desa_bulan import run_desa_bulan

STATIC_XLSX = DATA_DIR / "data_statis_denpasar_selatan.xlsx"

st.set_page_config(page_title="Eksperimen UAS ML - Banjir Denpasar Selatan", layout="wide")


def page_header(title, subtitle=""):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def section(title, description=""):
    st.subheader(title)
    if description:
        st.caption(description)


def callout(text, kind="info", title=""):
    st.info(f"**{title}**  \n{text}" if title else text)





page_header("Eksperimen UAS: Banjir Denpasar Selatan",
            "Implementasi awal machine learning dengan subset data nyata: hujan BMKG dan inventaris banjir 2024-2026.")

section("1. Inventaris kejadian banjir", "Satu baris = satu desa/kelurahan yang dilaporkan banjir pada satu tanggal.")
events = load_flood_inventory(DEFAULT_FLOOD_CSV)
st.dataframe(events[["tanggal", "desa_kelurahan", "keterangan_singkat", "sumber", "url"]],
             width="stretch", hide_index=True,
             column_config={"url": st.column_config.LinkColumn("tautan"), "tanggal": st.column_config.DateColumn("tanggal")})
c1, c2, c3 = st.columns(3)
c1.metric("Baris desa-hari", len(events))
c2.metric("Tanggal banjir", events["tanggal"].nunique())
c3.metric("Desa/kelurahan terdampak", events["desa_kelurahan"].nunique())

section("2. Data hujan BMKG", "Dari dataonline.bmkg.go.id. File Data Iklim Bulanan (kolom Periode, rainfall) dijalankan sebagai eksperimen "
        "bulanan; file Data Harian (kolom Tanggal, RR, ...) dijalankan sebagai eksperimen harian. Folder bawaan sudah berisi data bulanan "
        "Stasiun Geofisika Denpasar Des 2024 - Nov 2026.")
files = st.file_uploader("Unggah file BMKG (.xlsx, boleh banyak sekaligus)", type=["xlsx", "xls", "csv"], accept_multiple_files=True)
use_folder = DEFAULT_BMKG_DIR.exists() and any(p.suffix.lower() in (".xlsx", ".xls", ".csv") for p in DEFAULT_BMKG_DIR.iterdir())
if not files and use_folder:
    st.caption(f"Tidak ada unggahan: memakai file di folder {DEFAULT_BMKG_DIR.relative_to(DEFAULT_BMKG_DIR.parents[2])}.")

section("3. Pengaturan eksperimen")
c1, c2 = st.columns(2)
target = c1.selectbox("Target", ["banjir", "hujan_lebat"],
                      format_func=lambda v: {"banjir": "Hari banjir Denpasar Selatan", "hujan_lebat": "Hari hujan lebat (>= 50 mm)"}[v])
mode = c2.selectbox("Mode", ["deteksi", "prakiraan"],
                    format_func=lambda v: {"deteksi": "Deteksi pagi hari yang sama (t)", "prakiraan": "Prakiraan besok (t+1)"}[v])
c1, c2, c3 = st.columns(3)
valid_start = c1.text_input("Awal data validasi", SPLIT_VALID_START)
test_start = c2.text_input("Awal data uji", SPLIT_TEST_START)
seed = int(c3.number_input("Random seed", value=42, step=1))

if st.button("Jalankan eksperimen", type="primary", disabled=not (files or use_folder)):
    with st.spinner("Melatih baseline dan model ML..."):
        logs = []
        if files:
            tmp = Path(tempfile.mkdtemp(prefix="bmkg_"))
            for f in files:
                (tmp / f.name).write_bytes(f.getbuffer())
            src = tmp
        else:
            src = DEFAULT_BMKG_DIR
        try:
            monthly = [p for p in src.iterdir() if p.suffix.lower() in (".xlsx", ".xls") and is_monthly_bmkg(p)]
            if monthly:   # file 'Data Iklim Bulanan' -> eksperimen bulanan (walk-forward)
                r = run_monthly(monthly[0], DEFAULT_FLOOD_CSV, seed=seed, log=logs.append)
                r["test"] = r["metrics"]
                r["rr_stats"] = r["desc"].reset_index().rename(columns={"index": "statistik"})
                if STATIC_XLSX.exists():   # eksperimen kedua: desa x bulan (hujan + faktor fisik desa)
                    st.session_state["uas_desa"] = run_desa_bulan(monthly[0], STATIC_XLSX, DEFAULT_FLOOD_CSV, seed=seed, log=logs.append)
            else:
                st.session_state.pop("uas_desa", None)   # file 'Data Harian'
                r = run(src, DEFAULT_FLOOD_CSV, target=target, mode=mode,
                        valid_start=valid_start, test_start=test_start, seed=seed, log=logs.append)
            st.session_state["uas_result"] = r
            st.session_state["uas_log"] = logs
        except Exception as e:  # tampilkan pesan apa adanya, jangan sembunyikan
            st.error(f"Eksperimen gagal: {e}")

res = st.session_state.get("uas_result")
if res:
    section("4. Ringkasan data dan pembagian")
    st.dataframe(res["ringkasan"], width="stretch", hide_index=True)
    st.dataframe(res["rr_stats"], width="stretch", hide_index=True)
    st.dataframe(res["split"], width="stretch", hide_index=True)

    figs = {Path(p).name: p for p in res["figures"]}
    section("5. EDA")
    for name in ["eda1_timeseries_hujan_banjir.png", "eda1_hujan_bulanan_banjir.png", "eda3_bulanan.png", "eda2_distribusi_hujan_per_kelas.png",
                 "eda2_distribusi_per_kelas.png", "eda4_banjir_per_desa.png", "pipeline.png", "pipeline_bulanan.png"]:
        if name in figs:
            st.image(str(figs[name]), width="stretch")

    section("6. Metrik pada data uji",
            "Walk-forward: setiap bulan uji diprediksi oleh model yang hanya dilatih dengan bulan-bulan sebelumnya." if "desc" in res
            else "Ambang disetel pada data validasi; model dilatih ulang pada latih+validasi lalu diuji sekali.")
    st.dataframe(res["test"], width="stretch", hide_index=True)
    with st.expander("Metrik latih dan validasi"):
        st.dataframe(res["metrics"], width="stretch", hide_index=True)
    for name in ["hasil1_confusion_matrix_uji.png", "hasil1_confusion_matrix_walk_forward.png", "hasil2_timeline_uji.png",
                 "hasil2_timeline_walk_forward.png", "hasil3_pr_curve_uji.png", "hasil3_koefisien_logreg.png", "hasil4_feature_importance.png"]:
        if name in figs:
            st.image(str(figs[name]), width="stretch")
    st.caption(f"Seluruh tabel dan gambar tersimpan di {res['out']}. Info reproduksi: 00_run_info.json.")

desa = st.session_state.get("uas_desa")
if res and desa:
    st.divider()
    page_header("Eksperimen desa × bulan", "10 desa/kelurahan × 24 bulan; fitur hujan BMKG + faktor fisik desa (elevasi, lereng, jarak sungai).")
    dfig = {Path(p).name: p for p in desa["figures"]}
    section("7. Data dan pembagian (desa × bulan)")
    st.dataframe(desa["ringkasan"], width="stretch", hide_index=True)
    st.dataframe(desa["split"], width="stretch", hide_index=True)
    section("8. EDA desa × bulan")
    for name in ["eda1_heatmap_banjir_desa_bulan.png", "eda2_faktor_fisik_vs_banjir.png", "pipeline_desa_bulan.png"]:
        if name in dfig:
            st.image(str(dfig[name]), width="stretch")
    section("9. Metrik walk-forward desa × bulan", "Setiap bulan uji diprediksi oleh model yang hanya dilatih dengan bulan-bulan sebelumnya.")
    st.dataframe(desa["metrics"], width="stretch", hide_index=True)
    hold = Path(desa["out"]) / "13_metrik_holdout_latih_uji.csv"
    if hold.exists():
        with st.expander("Metrik holdout kronologis: latih (Des 2024 - Des 2025) dan uji (Jan - Nov 2026)"):
            st.dataframe(pd.read_csv(hold), width="stretch", hide_index=True)
    for name in ["hasil1_confusion_matrix_desa_bulan.png", "hasil2_pr_curve_desa_bulan.png", "hasil3_kesalahan_per_desa.png", "hasil4_kepentingan_fitur.png"]:
        if name in dfig:
            st.image(str(dfig[name]), width="stretch")
    section("10. Peringkat desa pada bulan basah")
    st.dataframe(desa["rank"], width="stretch", hide_index=True)
    st.caption(f"Tabel dan gambar desa × bulan tersimpan di {desa['out']}.")


if res:
    with st.expander("Log eksekusi"):
        st.code("\n".join(st.session_state.get("uas_log", [])))
