"""
experiment.py — menjalankan satu eksperimen lengkap dan menyimpan bukti
=========================================================================
Langkah:
 1. Muat data BMKG (nyata) + inventaris banjir (nyata, sumber terbuka).
 2. Potong ke periode 2024-2026 (dibatasi tanggal terakhir data BMKG).
 3. EDA: ringkasan, nilai kosong, statistik deskriptif, 4 visual.
 4. Fitur tanpa kebocoran; split kronologis latih/validasi/uji.
 5. Latih baseline + 3 model ML pada data latih; setel ambang di validasi.
 6. Latih ulang pada latih+validasi dengan hiperparameter & ambang yang sama;
    evaluasi SEKALI pada data uji.
 7. Simpan metrik, prediksi, gambar, dan info reproduksi (versi, seed, mesin).
Tidak ada angka yang ditulis tangan: semua tabel berasal dari kode ini.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from . import plots
from .config import (DEFAULT_FLOOD_CSV, DEFAULT_OUT_DIR, HEAVY_RAIN_MM, PERIOD_END, PERIOD_START,
                     RANDOM_SEED, SPLIT_TEST_START, SPLIT_VALID_START)
from .data_sources import daily_flood_label, load_bmkg, load_flood_inventory
from .evaluation import best_threshold, metrics, results_table
from .features import build_dataset
from .models import MajorityBaseline, MonthlyClimatologyBaseline, RainRuleBaseline, ml_models, model_config_table


def _split_masks(target_dates: pd.Series, valid_start: str, test_start: str):
    d = target_dates
    tr = d < pd.Timestamp(valid_start)
    va = (d >= pd.Timestamp(valid_start)) & (d < pd.Timestamp(test_start))
    te = d >= pd.Timestamp(test_start)
    return tr.to_numpy(), va.to_numpy(), te.to_numpy()


def run(bmkg_path, flood_csv=DEFAULT_FLOOD_CSV, out_dir=DEFAULT_OUT_DIR, target="banjir", mode="deteksi",
        valid_start=SPLIT_VALID_START, test_start=SPLIT_TEST_START, seed=RANDOM_SEED, log=print) -> dict:
    np.random.seed(seed)
    out = Path(out_dir) / f"{target}_{mode}"
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()

    # 1-2. Data
    wx_all, bmkg_info = load_bmkg(bmkg_path)
    events_all = load_flood_inventory(flood_csv)
    start = max(pd.Timestamp(PERIOD_START), wx_all.index.min())
    end = min(pd.Timestamp(PERIOD_END), wx_all.index.max())
    wx = wx_all.loc[start:end].copy()
    events = events_all[(events_all["tanggal"] >= start) & (events_all["tanggal"] <= end)].copy()
    lab = daily_flood_label(events, wx.index)
    log(f"BMKG: {bmkg_info['n_files']} file, stasiun {bmkg_info['stasiun']}, periode file {bmkg_info['periode']}")
    log(f"Dipakai: {start.date()} s.d. {end.date()} ({len(wx)} hari); hari banjir = {int(lab['banjir'].sum())}")

    ringkasan = pd.DataFrame([
        {"sumber": "BMKG Data Online - cuaca harian", "stasiun/cakupan": ", ".join(bmkg_info["stasiun"]) or "-",
         "jumlah_tersedia": f"{len(wx_all)} hari ({bmkg_info['periode'][0]} s.d. {bmkg_info['periode'][1]})",
         "jumlah_dipakai": f"{len(wx)} hari ({start.date()} s.d. {end.date()})",
         "kriteria": "periode 2024-2026 sesuai proposal tesis; seluruh hari dipakai (tanpa sampling acak)"},
        {"sumber": "Inventaris banjir sumber terbuka", "stasiun/cakupan": "Kecamatan Denpasar Selatan (10 desa/kelurahan)",
         "jumlah_tersedia": f"{len(events_all)} baris desa-hari, {events_all['tanggal'].nunique()} tanggal",
         "jumlah_dipakai": f"{len(events)} baris desa-hari, {events['tanggal'].nunique()} tanggal",
         "kriteria": "hanya kejadian dengan tanggal dan desa/kelurahan Denpasar Selatan yang disebut eksplisit"},
    ])
    ringkasan.to_csv(out / "01_ringkasan_data.csv", index=False)
    pd.DataFrame({"kolom": wx.columns, "n_kosong": wx.isna().sum().values,
                  "persen_kosong": (wx.isna().mean() * 100).round(2).values}).to_csv(out / "02_nilai_kosong.csv", index=False)
    desc = wx.describe().T.round(2)
    desc.to_csv(out / "03_statistik_deskriptif_cuaca.csv")
    rr = wx["RR"]
    rr_stats = pd.DataFrame([{
        "hari_dengan_RR": int(rr.notna().sum()), "hari_hujan_>=1mm": int((rr >= 1).sum()),
        f"hari_hujan_lebat_>={HEAVY_RAIN_MM:.0f}mm": int((rr >= HEAVY_RAIN_MM).sum()),
        "RR_maks_mm": float(rr.max()), "hari_banjir": int(lab["banjir"].sum()),
        "hari_banjir_dengan_RR>=50mm": int(((rr >= HEAVY_RAIN_MM) & (lab["banjir"] == 1)).sum()),
    }])
    rr_stats.to_csv(out / "04_ringkasan_hujan_banjir.csv", index=False)

    # 3. Visual EDA
    figs = [plots.eda_timeseries(wx, lab, [valid_start, test_start], fig_dir),
            plots.eda_monthly(wx, lab, fig_dir), plots.eda_desa(events, fig_dir)]

    # 4. Dataset + split
    X, y, info = build_dataset(wx, lab, target=target, mode=mode)
    tdates = info["target_date"]
    figs.append(plots.eda_rain_by_class(X, y, fig_dir))
    figs.append(plots.pipeline_diagram(fig_dir, mode, target))
    tr, va, te = _split_masks(tdates, valid_start, test_start)
    split = pd.DataFrame([
        {"partisi": n, "awal": str(tdates[m].min().date()) if m.any() else "-", "akhir": str(tdates[m].max().date()) if m.any() else "-",
         "n_hari": int(m.sum()), "n_positif": int(y[m].sum()), "prevalensi": round(float(y[m].mean()), 4) if m.any() else np.nan}
        for n, m in [("latih", tr), ("validasi", va), ("uji", te)]])
    split.to_csv(out / "05_pembagian_data.csv", index=False)
    log(split.to_string(index=False))
    if y[tr].sum() == 0:
        raise RuntimeError("Data latih tidak memuat kasus positif; ubah batas split atau target.")

    score_col = "RR_t" if "RR_t" in X.columns else "RR_lag1"
    date_series = pd.Series(tdates.values, index=X.index)
    baselines = {
        "Baseline: mayoritas": MajorityBaseline(),
        "Baseline: aturan hujan >= 50 mm": RainRuleBaseline(score_col),
        "Baseline: klimatologi bulanan": MonthlyClimatologyBaseline(date_series),
    }
    models = ml_models(seed)
    rows, thresholds, final_probs, final_preds, fitted = [], {}, {}, {}, {}

    # 5. Latih di latih, setel ambang di validasi
    for name, mdl in {**baselines, **models}.items():
        m = clone(mdl) if name in models else mdl
        m.fit(X[tr], y[tr])
        p_tr, p_va = m.predict_proba(X[tr])[:, 1], m.predict_proba(X[va])[:, 1]
        if name in models or name == "Baseline: klimatologi bulanan":
            thr, note = best_threshold(y[va], p_va)
        else:
            thr, note = np.nan, "aturan tetap (tanpa ambang)"
        thresholds[name] = thr
        for part, msk, p in [("latih", tr, p_tr), ("validasi", va, p_va)]:
            yhat = (p >= thr).astype(int) if not np.isnan(thr) else m.predict(X[msk])
            rows.append({"model": name, "partisi": part, "catatan_ambang": note, "ambang": thr, **metrics(y[msk], p, yhat)})

    # 6. Latih ulang (latih+validasi) lalu uji sekali
    trva = tr | va
    for name, mdl in {**baselines, **models}.items():
        m = clone(mdl) if name in models else mdl
        m.fit(X[trva], y[trva])
        fitted[name] = m
        p_te = m.predict_proba(X[te])[:, 1]
        thr = thresholds[name]
        yhat = (p_te >= thr).astype(int) if not np.isnan(thr) else m.predict(X[te])
        final_probs[name], final_preds[name] = p_te, yhat
        rows.append({"model": name, "partisi": "uji", "catatan_ambang": "model dilatih ulang pada latih+validasi", "ambang": thr, **metrics(y[te], p_te, yhat)})
    res = results_table(rows)
    res.to_csv(out / "06_metrik_semua_partisi.csv", index=False)
    test_tbl = res[res["partisi"] == "uji"].drop(columns=["partisi", "catatan_ambang"])
    test_tbl.to_csv(out / "07_metrik_uji.csv", index=False)
    log("\nMetrik data uji:\n" + test_tbl.to_string(index=False))

    # 7. Visual hasil
    ml_names = list(models)
    best_ml = max(ml_names, key=lambda n: (np.nan_to_num(res[(res.model == n) & (res.partisi == "validasi")]["PR_AUC"].iloc[0], nan=-1)))
    show = ["Baseline: aturan hujan >= 50 mm", best_ml]
    figs.append(plots.confusion_plots(y[te], {k: final_preds[k] for k in show}, fig_dir))
    figs.append(plots.test_timeline(tdates[te].values, y[te].values,
                                    {k: final_probs[k] for k in show}, {k: (0.5 if np.isnan(thresholds[k]) else thresholds[k]) for k in show}, fig_dir))
    figs.append(plots.pr_curves(y[te].values, {k: final_probs[k] for k in ["Baseline: aturan hujan >= 50 mm", "Baseline: klimatologi bulanan", *ml_names]}, fig_dir))
    pi_mask = va if y[va].sum() > 0 else tr
    pi = permutation_importance(clone(models[best_ml]).fit(X[tr], y[tr]), X[pi_mask], y[pi_mask],
                                scoring="average_precision", n_repeats=20, random_state=seed)
    figs.append(plots.feature_importance(X.columns, pi.importances_mean, fig_dir,
                                         f"{best_ml}: kepentingan fitur ({'validasi' if pi_mask is va else 'latih'})"))
    pred_df = pd.DataFrame({"tanggal_target": tdates[te].dt.date.values, "aktual": y[te].values,
                            score_col: X.loc[te, score_col].values})
    for k in final_probs:
        pred_df[f"skor_{k}"] = np.round(final_probs[k], 4)
        pred_df[f"prediksi_{k}"] = final_preds[k]
    pred_df.to_csv(out / "08_prediksi_uji.csv", index=False)
    errors = pred_df[(pred_df["aktual"] == 1) | (pred_df[f"prediksi_{best_ml}"] == 1)]
    errors.to_csv(out / "09_contoh_benar_salah_uji.csv", index=False)
    model_config_table(seed).to_csv(out / "10_konfigurasi_model.csv", index=False)

    run_info = {
        "tanggal_run": started.isoformat(timespec="seconds"),
        "target": target, "mode": mode, "seed": seed,
        "split": {"validasi_mulai": valid_start, "uji_mulai": test_start},
        "fitur": list(X.columns), "model_ML_terbaik_di_validasi(PR-AUC)": best_ml,
        "bmkg": {k: v for k, v in bmkg_info.items() if k != "files"}, "bmkg_files": bmkg_info["files"],
        "inventaris_banjir": str(Path(flood_csv).name),
        "lingkungan": {"python": sys.version.split()[0], "platform": platform.platform(), "prosesor": platform.processor() or platform.machine(),
                       "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                       "matplotlib": __import__("matplotlib").__version__},
        "gambar": [str(Path(f).name) for f in figs],
    }
    (out / "00_run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"\nSelesai. Output: {out}")
    return {"out": out, "metrics": res, "test": test_tbl, "split": split, "ringkasan": ringkasan,
            "rr_stats": rr_stats, "figures": figs, "run_info": run_info, "best_ml": best_ml}
