"""
monthly.py — eksperimen dengan data hujan BULANAN BMKG
=======================================================
Dipakai bila yang tersedia adalah unduhan BMKG Data Online menu Data Iklim
Bulanan (kolom 'Periode' = YYYY-MM, 'rainfall' = jumlah hujan sebulan, mm).

Tugas: klasifikasi "bulan banjir" di Kecamatan Denpasar Selatan
(label = 1 bila minimal satu tanggal banjir pada bulan itu tercatat di
inventaris sumber terbuka), dari curah hujan bulan itu dan bulan sebelumnya.

Karena jumlah bulan sangat sedikit, evaluasi utama memakai walk-forward
(expanding window): untuk setiap bulan m, model dilatih HANYA dengan bulan
sebelum m, lalu memprediksi m. Tidak ada informasi masa depan yang dipakai.
Evaluasi tambahan: holdout kronologis (latih s.d. akhir 2025, uji 2026).
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import plots
from .config import BMKG_MISSING_CODES, DEFAULT_FLOOD_CSV, DEFAULT_OUT_DIR, RANDOM_SEED
from .data_sources import load_flood_inventory
from .evaluation import metrics, results_table

# Kategori curah hujan bulanan BMKG: rendah 0-100, menengah 100-300, tinggi 300-500, sangat tinggi >500 mm
MONTHLY_HIGH_MM = 300.0


# ------------------------------------------------------------------ data
def is_monthly_bmkg(path) -> bool:
    try:
        raw = pd.read_excel(path, header=None, dtype=str, nrows=20)
    except Exception:
        return False
    return any(str(v).strip().lower() == "periode" for v in raw.iloc[:, 0].tolist())


def load_bmkg_monthly(path) -> tuple[pd.Series, dict]:
    raw = pd.read_excel(path, header=None, dtype=str)
    meta, h = {}, None
    for i in range(len(raw)):
        cells = [str(v).strip() for v in raw.iloc[i].tolist() if str(v).strip() not in ("", "nan", "None")]
        if cells and cells[0].lower() == "periode":
            h = i
            break
        if len(cells) >= 2:
            meta[cells[0].rstrip(":").strip()] = cells[-1].lstrip(":").strip()
    if h is None:
        raise ValueError("Baris judul 'Periode' tidak ditemukan")
    df = raw.iloc[h + 1:, :2].copy()
    df.columns = ["periode", "rainfall"]
    df["periode"] = pd.to_datetime(df["periode"], format="%Y-%m", errors="coerce")
    df = df[df["periode"].notna()]
    df["rainfall"] = pd.to_numeric(df["rainfall"], errors="coerce")
    n_codes = {str(k): int((df["rainfall"] == k).sum()) for k in BMKG_MISSING_CODES}
    df.loc[df["rainfall"].isin(BMKG_MISSING_CODES), "rainfall"] = np.nan
    s = df.set_index("periode")["rainfall"].sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))
    s.index.name = "bulan"
    info = {"metadata": meta, "n_bulan": int(len(s)), "n_kosong": int(s.isna().sum()), "kode_khusus": n_codes,
            "periode": (s.index.min().strftime("%Y-%m"), s.index.max().strftime("%Y-%m"))}
    return s, info


def monthly_labels(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    ev = events.copy()
    ev["bulan"] = ev["tanggal"].dt.to_period("M").dt.to_timestamp()
    g = ev.groupby("bulan").agg(n_tanggal_banjir=("tanggal", "nunique"), n_desa_banjir=("desa_kelurahan", "nunique"))
    lab = g.reindex(index).fillna(0).astype(int)
    lab["banjir"] = (lab["n_tanggal_banjir"] > 0).astype(int)
    return lab


def monthly_features(rr: pd.Series, lab: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=rr.index)
    X["RR_bulan"] = rr                                      # hujan bulan m (tersedia pada akhir bulan m)
    X["RR_bulan_lalu"] = rr.shift(1)
    X["RR_2bulan"] = rr.rolling(2, min_periods=1).sum()
    m = rr.index.month
    X["musim_sin"] = np.sin(2 * np.pi * m / 12)
    X["musim_cos"] = np.cos(2 * np.pi * m / 12)
    X["banjir_bulan_lalu"] = lab["banjir"].shift(1)         # hanya untuk baseline persistensi
    return X


# --------------------------------------------------------------- models
ML_FEATURES = ["RR_bulan", "RR_bulan_lalu", "RR_2bulan", "musim_sin", "musim_cos"]


def monthly_models(seed=RANDOM_SEED) -> dict:
    return {
        "Regresi Logistik": Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler()),
                                      ("model", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, random_state=seed))]),
        "Regresi Logistik (hanya RR_bulan)": Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler()),
                                      ("model", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, random_state=seed))]),
        "Random Forest": Pipeline([("imputasi", SimpleImputer(strategy="median")),
                                   ("model", RandomForestClassifier(n_estimators=300, max_depth=2, min_samples_leaf=2,
                                                                    class_weight="balanced", random_state=seed))]),
    }


def _feat_cols(name):
    return ["RR_bulan"] if "hanya RR_bulan" in name else ML_FEATURES


def _baseline_predict(name, X_tr, y_tr, X_te):
    if name == "Baseline: mayoritas":
        p = np.full(len(X_te), y_tr.mean()); return p, (p >= 0.5).astype(int)
    if name == f"Baseline: aturan hujan bulanan >= {MONTHLY_HIGH_MM:.0f} mm":
        s = X_te["RR_bulan"].fillna(0).to_numpy(); return np.clip(s / (2 * MONTHLY_HIGH_MM), 0, 1), (s >= MONTHLY_HIGH_MM).astype(int)
    if name == "Baseline: persistensi (bulan lalu)":
        b = X_te["banjir_bulan_lalu"].fillna(0).to_numpy(); return b.astype(float), b.astype(int)
    raise KeyError(name)


BASELINES = ["Baseline: mayoritas", f"Baseline: aturan hujan bulanan >= {MONTHLY_HIGH_MM:.0f} mm", "Baseline: persistensi (bulan lalu)"]


def _fit_predict(name, mdl, X_tr, y_tr, X_te):
    if name in BASELINES:
        return _baseline_predict(name, X_tr, y_tr, X_te)
    if y_tr.nunique() < 2:                                  # belum bisa melatih: pakai prevalensi
        p = np.full(len(X_te), float(y_tr.mean())); return p, (p >= 0.5).astype(int)
    m = clone(mdl).fit(X_tr[_feat_cols(name)], y_tr)
    p = m.predict_proba(X_te[_feat_cols(name)])[:, 1]
    return p, (p >= 0.5).astype(int)


# ------------------------------------------------------------------ run
def run_monthly(bmkg_file, flood_csv=DEFAULT_FLOOD_CSV, out_dir=DEFAULT_OUT_DIR, min_train=6,
                holdout_test_start="2026-01-01", seed=RANDOM_SEED, log=print) -> dict:
    np.random.seed(seed)
    out = Path(out_dir) / "banjir_bulanan"
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()

    rr, info = load_bmkg_monthly(bmkg_file)
    events_all = load_flood_inventory(flood_csv)
    start, end = rr.index.min(), rr.index.max() + pd.offsets.MonthEnd(0)
    events = events_all[(events_all["tanggal"] >= start) & (events_all["tanggal"] <= end)]
    lab = monthly_labels(events, rr.index)
    X = monthly_features(rr, lab)
    y = lab["banjir"]
    log(f"BMKG bulanan: {info['metadata'].get('NAMA STASIUN', '?')} ({info['metadata'].get('ID WMO', '?')}), "
        f"{info['periode'][0]} s.d. {info['periode'][1]}, {info['n_bulan']} bulan; bulan banjir = {int(y.sum())}")

    # ---- ringkasan & EDA tabel
    ringkasan = pd.DataFrame([
        {"sumber": "BMKG Data Online - Data Iklim Bulanan (curah hujan bulanan)",
         "stasiun/cakupan": f"{info['metadata'].get('NAMA STASIUN', '')} (WMO {info['metadata'].get('ID WMO', '')}; "
                            f"lintang {info['metadata'].get('LINTANG', '')}, bujur {info['metadata'].get('BUJUR', '')})",
         "jumlah_tersedia": f"{info['n_bulan']} bulan ({info['periode'][0]} s.d. {info['periode'][1]})",
         "jumlah_dipakai": f"{int(rr.notna().sum())} bulan", "kriteria": "seluruh bulan pada file unduhan; tanpa sampling acak"},
        {"sumber": "Inventaris banjir sumber terbuka (BPBD, BNPB, berita)", "stasiun/cakupan": "Kecamatan Denpasar Selatan",
         "jumlah_tersedia": f"{events_all['tanggal'].nunique()} tanggal ({events_all['tanggal'].min().date()} s.d. {events_all['tanggal'].max().date()})",
         "jumlah_dipakai": f"{events['tanggal'].nunique()} tanggal dalam periode data hujan -> {int(y.sum())} bulan banjir",
         "kriteria": "kejadian dengan tanggal dan desa/kelurahan Denpasar Selatan yang disebut eksplisit"},
    ])
    ringkasan.to_csv(out / "01_ringkasan_data.csv", index=False)
    data_bulanan = pd.concat([rr.rename("RR_bulan_mm"), lab], axis=1)
    data_bulanan.index = data_bulanan.index.strftime("%Y-%m")
    data_bulanan.to_csv(out / "02_data_bulanan_dipakai.csv")
    desc = pd.DataFrame({"semua_bulan": rr.describe(), "bulan_banjir": rr[y == 1].describe(),
                         "bulan_tidak_banjir": rr[y == 0].describe()}).round(1)
    desc.to_csv(out / "03_statistik_hujan_bulanan.csv")
    log(desc.to_string())

    # ---- EDA visual
    figs = []
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(rr.index, rr.values, width=25, color=[plots.RED if v else plots.BLUE for v in y.values])
    ax.axhline(MONTHLY_HIGH_MM, color=plots.GREY, ls="--", lw=1)
    ax.text(rr.index[0], MONTHLY_HIGH_MM + 10, f" kategori tinggi BMKG >= {MONTHLY_HIGH_MM:.0f} mm", fontsize=8)
    ax.set_ylabel("curah hujan (mm/bulan)")
    ax.set_title(f"Curah hujan bulanan {info['metadata'].get('NAMA STASIUN', '')} (merah = bulan banjir Denpasar Selatan)")
    figs.append(plots._save(fig, fig_dir, "eda1_hujan_bulanan_banjir.png"))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for k, c, lbl in [(0, plots.GREY, "tidak banjir"), (1, plots.RED, "banjir")]:
        v = rr[y == k].values
        axes[0].scatter(np.full(len(v), k) + np.random.default_rng(seed).uniform(-0.08, 0.08, len(v)), v, color=c, s=40, edgecolor="k", zorder=3)
        axes[0].boxplot(v, positions=[k], widths=0.4, showfliers=False)
    axes[0].set_xticks([0, 1], [f"tidak banjir (n={int((y == 0).sum())})", f"banjir (n={int(y.sum())})"])
    axes[0].set_ylabel("mm/bulan"); axes[0].set_title("Hujan bulanan per kelas")
    axes[1].scatter(X.loc[y == 0, "RR_bulan_lalu"], X.loc[y == 0, "RR_bulan"], color=plots.GREY, s=35, label="tidak banjir")
    axes[1].scatter(X.loc[y == 1, "RR_bulan_lalu"], X.loc[y == 1, "RR_bulan"], color=plots.RED, s=50, edgecolor="k", label="banjir")
    axes[1].set_xlabel("hujan bulan lalu (mm)"); axes[1].set_ylabel("hujan bulan ini (mm)"); axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("Hujan bulan ini vs bulan lalu")
    fig.tight_layout(); figs.append(plots._save(fig, fig_dir, "eda2_distribusi_per_kelas.png"))
    figs.append(plots.eda_desa(events, fig_dir))
    figs.append(_pipeline_monthly(fig_dir, min_train))

    models = monthly_models(seed)
    all_names = BASELINES + list(models)

    # ---- evaluasi 1: walk-forward
    rows_pred = []
    for i in range(min_train, len(X)):
        tr_idx, te_idx = X.index[:i], X.index[i:i + 1]
        for name in all_names:
            p, yhat = _fit_predict(name, models.get(name), X.loc[tr_idx], y.loc[tr_idx], X.loc[te_idx])
            rows_pred.append({"bulan": te_idx[0].strftime("%Y-%m"), "model": name, "aktual": int(y.loc[te_idx[0]]),
                              "skor": round(float(p[0]), 4), "prediksi": int(yhat[0]), "n_bulan_latih": i,
                              "n_banjir_latih": int(y.loc[tr_idx].sum())})
    wf = pd.DataFrame(rows_pred)
    wf.to_csv(out / "04_prediksi_walk_forward.csv", index=False)
    rows = []
    for name in all_names:
        d = wf[wf.model == name]
        rows.append({"evaluasi": "walk-forward", "model": name, **metrics(d.aktual, d.skor, d.prediksi)})

    # ---- evaluasi 2: holdout kronologis
    tr = X.index < pd.Timestamp(holdout_test_start); te = ~tr
    hold_pred = {}
    for name in all_names:
        p, yhat = _fit_predict(name, models.get(name), X[tr], y[tr], X[te])
        hold_pred[name] = (p, yhat)
        rows.append({"evaluasi": f"holdout (uji >= {holdout_test_start[:7]})", "model": name, **metrics(y[te], p, yhat)})
    res = results_table(rows)
    res.to_csv(out / "05_metrik.csv", index=False)
    split = pd.DataFrame([
        {"skema": "walk-forward", "latih": f"bulan sebelum m (minimal {min_train} bulan)", "uji": f"{wf.bulan.min()} s.d. {wf.bulan.max()}",
         "n_uji": int(wf.bulan.nunique()), "n_banjir_uji": int(wf.drop_duplicates('bulan').aktual.sum())},
        {"skema": "holdout", "latih": f"{X.index[tr].min():%Y-%m} s.d. {X.index[tr].max():%Y-%m} ({int(tr.sum())} bulan, {int(y[tr].sum())} banjir)",
         "uji": f"{X.index[te].min():%Y-%m} s.d. {X.index[te].max():%Y-%m}", "n_uji": int(te.sum()), "n_banjir_uji": int(y[te].sum())},
    ])
    split.to_csv(out / "06_pembagian_data.csv", index=False)
    log(split.to_string(index=False)); log(res.to_string(index=False))

    # ---- visual hasil (walk-forward)
    show = [BASELINES[1], "Regresi Logistik", "Random Forest"]
    yt = wf[wf.model == show[0]].aktual.values
    figs.append(plots.confusion_plots(yt, {k: wf[wf.model == k].prediksi.values for k in show}, fig_dir,
                                      title=f"Confusion matrix walk-forward ({len(yt)} bulan uji, {int(yt.sum())} bulan banjir)"))
    figs[-1] = _rename(figs[-1], "hasil1_confusion_matrix_walk_forward.png")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    months = pd.to_datetime(wf[wf.model == show[0]].bulan)
    for k, c in zip(show, [plots.GREY, plots.BLUE, plots.ORANGE]):
        ax.plot(months, wf[wf.model == k].skor.values, "o-", color=c, ms=4, lw=1.2, label=k)
    pos = yt == 1
    ax.scatter(months[pos], np.full(pos.sum(), 1.04), marker="v", color=plots.RED, s=60, label="bulan banjir aktual", zorder=5)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_ylim(0, 1.1); ax.set_ylabel("skor / peluang")
    ax.set_title("Prediksi walk-forward per bulan (model dilatih hanya dengan bulan sebelumnya)")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    figs.append(plots._save(fig, fig_dir, "hasil2_timeline_walk_forward.png"))
    # koefisien regresi logistik (dilatih pada semua bulan, hanya untuk interpretasi)
    lr = clone(models["Regresi Logistik"]).fit(X[ML_FEATURES], y)
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=ML_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(coef.index, coef.values, color=[plots.RED if v > 0 else plots.BLUE for v in coef.values])
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("koefisien (fitur terstandardisasi)")
    ax.set_title("Regresi Logistik: arah pengaruh fitur (semua bulan)", fontsize=9)
    figs.append(plots._save(fig, fig_dir, "hasil3_koefisien_logreg.png"))
    coef.rename("koefisien_terstandardisasi").to_csv(out / "07_koefisien_logreg.csv")

    salah_benar = wf[wf.model.isin(show)].pivot_table(index=["bulan", "aktual"], columns="model", values="prediksi").reset_index()
    salah_benar = salah_benar.merge(data_bulanan["RR_bulan_mm"].rename_axis("bulan").reset_index(), on="bulan")
    salah_benar.to_csv(out / "08_contoh_benar_salah.csv", index=False)

    cfg = pd.DataFrame([{"model": k, "fitur": ", ".join(_feat_cols(k)),
                         "parameter": {p: v for p, v in (m.named_steps["model"].get_params().items()) if p in
                                       ("C", "class_weight", "n_estimators", "max_depth", "min_samples_leaf", "random_state")}}
                        for k, m in models.items()] +
                       [{"model": b, "fitur": "-", "parameter": "aturan tetap"} for b in BASELINES])
    cfg.to_csv(out / "09_konfigurasi_model.csv", index=False)
    run_info = {
        "tanggal_run": started.isoformat(timespec="seconds"), "granularitas": "bulanan", "seed": seed,
        "walk_forward_min_bulan_latih": min_train, "holdout_uji_mulai": holdout_test_start, "ambang_prediksi": 0.5,
        "bmkg": info, "file_bmkg": Path(bmkg_file).name, "inventaris_banjir": Path(flood_csv).name,
        "lingkungan": {"python": sys.version.split()[0], "platform": platform.platform(),
                       "prosesor": platform.processor() or platform.machine(), "numpy": np.__version__,
                       "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "gambar": [Path(f).name for f in figs],
    }
    (out / "00_run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"Selesai. Output: {out}")
    return {"out": out, "metrics": res, "split": split, "ringkasan": ringkasan, "desc": desc,
            "walk_forward": wf, "figures": figs, "run_info": run_info, "data": data_bulanan}


def _rename(p: Path, new: str) -> Path:
    q = p.with_name(new)
    p.replace(q)
    return q


def _pipeline_monthly(fig_dir, min_train):
    from matplotlib.patches import FancyBboxPatch
    steps = [
        ("Data nyata", "BMKG: hujan bulanan\nStasiun Geofisika Denpasar\n+ inventaris banjir\n(BPBD/BNPB/berita)"),
        ("Label & fitur", "bulan banjir = 1 bila ada\ntanggal banjir Densel\nfitur: hujan bulan ini,\nbulan lalu, 2 bulan, musim"),
        ("Pembagian waktu", f"walk-forward: latih\nbulan < m (min {min_train}),\nuji bulan m\n+ holdout 2026"),
        ("Model", "baseline: mayoritas,\naturan >= 300 mm,\npersistensi\nML: LogReg, RF"),
        ("Evaluasi", "precision, recall, F1,\nROC-AUC, PR-AUC\nconfusion matrix\ncontoh benar/salah"),
    ]
    fig, ax = plt.subplots(figsize=(11, 2.7)); ax.axis("off")
    w, gap = 1.9, 0.3
    for i, (t, d) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1.7, boxstyle="round,pad=0.03", fc="#EAF1FB", ec=plots.BLUE))
        ax.text(x + w / 2, 1.47, t, ha="center", va="center", fontweight="bold", fontsize=9)
        ax.text(x + w / 2, 0.66, d, ha="center", va="center", fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.85), xytext=(x + w + 0.02, 0.85), arrowprops=dict(arrowstyle="->", color=plots.BLUE))
    ax.set_xlim(-0.1, len(steps) * (w + gap)); ax.set_ylim(-0.1, 1.85)
    ax.set_title("Alur pipeline eksperimen bulanan (target: bulan banjir Denpasar Selatan)", fontsize=10)
    return plots._save(fig, fig_dir, "pipeline_bulanan.png")
