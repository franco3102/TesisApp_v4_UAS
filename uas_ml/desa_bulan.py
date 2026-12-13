"""
desa_bulan.py — eksperimen per DESA/KELURAHAN x BULAN (Denpasar Selatan)
=========================================================================
Unit data : satu desa/kelurahan pada satu bulan (10 desa x jumlah bulan).
Label     : 1 bila desa itu tercatat banjir pada bulan itu (inventaris banjir).
Fitur     : - hujan bulanan BMKG (sama untuk semua desa pada bulan yang sama):
              RR_bulan, RR_bulan_lalu, RR_2bulan, musim_sin, musim_cos
            - faktor fisik desa (tetap sepanjang waktu): elevasi rata-rata,
              elevasi minimum, kemiringan lereng rata-rata, jarak ke sungai.
Penduduk dan fasilitas TIDAK menjadi fitur (komponen paparan, sesuai desain
tesis); keduanya dipakai di tabel peringkat desa.

Evaluasi utama: walk-forward per bulan. Untuk setiap bulan m, model dilatih
dengan SEMUA desa pada bulan-bulan sebelum m, lalu memprediksi 10 desa pada
bulan m. Tidak ada informasi dari bulan m atau sesudahnya yang dipakai.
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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import plots
from .config import DEFAULT_FLOOD_CSV, DEFAULT_OUT_DIR, RANDOM_SEED
from .data_sources import load_flood_inventory
from .evaluation import metrics, results_table
from .monthly import MONTHLY_HIGH_MM, load_bmkg_monthly

KECAMATAN = "Denpasar Selatan"
RAIN_FEATURES = ["RR_bulan", "RR_bulan_lalu", "RR_2bulan", "musim_sin", "musim_cos"]
PHYS_FEATURES = ["elev_mean_m", "elev_min_m", "slope_mean_pct", "jarak_ke_sungai_m"]
ALL_FEATURES = RAIN_FEATURES + PHYS_FEATURES


# ----------------------------------------------------------------- data
def load_static(xlsx_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Data statis per desa dari basis data tesis (sheet ADMIN_MASTER, DEM_SLOPE,
    PENDUDUK_BPS, KELURAHAN_SUNGAI, FASILITAS), khusus Kecamatan Denpasar Selatan.
    Return (tabel desa, tabel fasilitas)."""
    x = pd.read_excel(xlsx_path, sheet_name=None)
    am = x["ADMIN_MASTER"]
    am = am[am["kecamatan"].str.strip() == KECAMATAN][["id_wilayah", "kelurahan", "luas_km2", "latitude", "longitude"]]
    dem = x["DEM_SLOPE"][["id_wilayah", "elev_min_m", "elev_max_m", "elev_mean_m", "slope_mean_pct", "slope_max_pct"]]
    pend = x["PENDUDUK_BPS"][["id_wilayah", "jumlah_penduduk", "jumlah_kk"]]
    sung = x["KELURAHAN_SUNGAI"][["id_wilayah", "id_sungai_terdekat", "jarak_ke_sungai_m"]]
    if "SUNGAI" in x:
        sung = sung.merge(x["SUNGAI"][["id_sungai", "nama_sungai"]].rename(columns={"id_sungai": "id_sungai_terdekat"}),
                          on="id_sungai_terdekat", how="left")
    fas = x["FASILITAS"]
    fas = fas[fas["id_wilayah"].isin(am["id_wilayah"])].copy()
    d = am.merge(dem, on="id_wilayah", how="left").merge(pend, on="id_wilayah", how="left").merge(sung, on="id_wilayah", how="left")
    d["kepadatan_penduduk_per_km2"] = d["jumlah_penduduk"] / d["luas_km2"]
    d["jumlah_fasilitas"] = d["id_wilayah"].map(fas.groupby("id_wilayah").size()).fillna(0).astype(int)
    return d.reset_index(drop=True), fas


def plausibility_check(static: pd.DataFrame) -> pd.DataFrame:
    """Catatan kewajaran fisik (bukan koreksi data): Denpasar Selatan adalah dataran
    rendah pesisir, sehingga lereng rata-rata > 5% atau elevasi rata-rata > 15 m
    per desa perlu dicek ulang ke hasil QGIS."""
    rows = []
    for _, r in static.iterrows():
        notes = []
        if r["slope_mean_pct"] > 5:
            notes.append(f"lereng rata-rata {r['slope_mean_pct']}% > 5%")
        if r["elev_mean_m"] > 15:
            notes.append(f"elevasi rata-rata {r['elev_mean_m']} m > 15 m")
        if r.get("jumlah_kk", 1) == 0:
            notes.append("jumlah_kk = 0")
        rows.append({"id_wilayah": r["id_wilayah"], "kelurahan": r["kelurahan"],
                     "catatan_cek": "; ".join(notes) if notes else "-"})
    return pd.DataFrame(rows)


def build_panel(rr: pd.Series, static: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    months = rr.index
    rain = pd.DataFrame({"bulan": months, "RR_bulan": rr.values, "RR_bulan_lalu": rr.shift(1).values,
                         "RR_2bulan": rr.rolling(2, min_periods=1).sum().values,
                         "musim_sin": np.sin(2 * np.pi * months.month / 12), "musim_cos": np.cos(2 * np.pi * months.month / 12)})
    ev = events.copy()
    ev["bulan"] = ev["tanggal"].dt.to_period("M").dt.to_timestamp()
    name2id = dict(zip(static["kelurahan"], static["id_wilayah"]))
    ev["id_wilayah"] = ev["desa_kelurahan"].map(name2id)
    missing = sorted(set(ev.loc[ev["id_wilayah"].isna(), "desa_kelurahan"]))
    if missing:
        raise ValueError(f"Desa di inventaris tidak ada di ADMIN_MASTER: {missing}")
    lab = ev.groupby(["id_wilayah", "bulan"])["tanggal"].nunique().rename("n_tanggal_banjir").reset_index()
    panel = static[["id_wilayah", "kelurahan"] + PHYS_FEATURES].merge(rain, how="cross")
    panel = panel.merge(lab, on=["id_wilayah", "bulan"], how="left")
    panel["n_tanggal_banjir"] = panel["n_tanggal_banjir"].fillna(0).astype(int)
    panel["banjir"] = (panel["n_tanggal_banjir"] > 0).astype(int)
    return panel.sort_values(["bulan", "id_wilayah"]).reset_index(drop=True)


# --------------------------------------------------------------- models
def models(seed=RANDOM_SEED) -> dict:
    lr = lambda: Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler()),
                           ("model", LogisticRegression(class_weight="balanced", C=0.5, max_iter=3000, random_state=seed))])
    return {
        "Regresi Logistik (hujan saja)": (lr(), RAIN_FEATURES),
        "Regresi Logistik (hujan + fisik desa)": (lr(), ALL_FEATURES),
        "Random Forest (hujan + fisik desa)": (Pipeline([("imputasi", SimpleImputer(strategy="median")),
                                                ("model", RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=3,
                                                                                 class_weight="balanced", random_state=seed))]),
                                               ALL_FEATURES),
    }


BASELINES = ["Baseline: mayoritas", f"Baseline: aturan hujan bulanan >= {MONTHLY_HIGH_MM:.0f} mm",
             "Baseline: frekuensi historis desa"]


def _predict(name, spec, tr: pd.DataFrame, te: pd.DataFrame):
    if name == BASELINES[0]:
        p = np.full(len(te), tr["banjir"].mean()); return p, (p >= 0.5).astype(int)
    if name == BASELINES[1]:
        s = te["RR_bulan"].fillna(0).to_numpy(); return np.clip(s / (2 * MONTHLY_HIGH_MM), 0, 1), (s >= MONTHLY_HIGH_MM).astype(int)
    if name == BASELINES[2]:   # proporsi bulan banjir per desa di masa lalu (pemulusan Jeffreys), ambang 0,5
        g = tr.groupby("id_wilayah")["banjir"].agg(["sum", "count"])
        rate = (g["sum"] + 0.5) / (g["count"] + 1.0)
        p = te["id_wilayah"].map(rate).fillna(0.5 / (len(tr) / max(1, tr["id_wilayah"].nunique()) + 1)).to_numpy()
        return p, (p >= 0.5).astype(int)
    mdl, feats = spec
    if tr["banjir"].nunique() < 2:
        p = np.full(len(te), tr["banjir"].mean()); return p, (p >= 0.5).astype(int)
    m = clone(mdl).fit(tr[feats], tr["banjir"])
    p = m.predict_proba(te[feats])[:, 1]
    return p, (p >= 0.5).astype(int)


# ------------------------------------------------------------------ run
def run_desa_bulan(bmkg_monthly_file, static_xlsx, flood_csv=DEFAULT_FLOOD_CSV, out_dir=DEFAULT_OUT_DIR,
                   min_train_months=6, seed=RANDOM_SEED, log=print) -> dict:
    np.random.seed(seed)
    out = Path(out_dir) / "banjir_desa_bulan"
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()

    rr, binfo = load_bmkg_monthly(bmkg_monthly_file)
    static, fas = load_static(static_xlsx)
    ev_all = load_flood_inventory(flood_csv)
    start, end = rr.index.min(), rr.index.max() + pd.offsets.MonthEnd(0)
    events = ev_all[(ev_all["tanggal"] >= start) & (ev_all["tanggal"] <= end)]
    panel = build_panel(rr, static, events)
    months = sorted(panel["bulan"].unique())
    log(f"Panel: {panel['id_wilayah'].nunique()} desa x {len(months)} bulan = {len(panel)} baris; "
        f"desa-bulan banjir = {int(panel['banjir'].sum())}")

    # ---- tabel data
    ringkasan = pd.DataFrame([
        {"data": "HUJAN_BMKG (bulanan)", "sumber": f"BMKG Data Online, {binfo['metadata'].get('NAMA STASIUN', '')} (WMO {binfo['metadata'].get('ID WMO', '')})",
         "tersedia": f"{binfo['n_bulan']} bulan ({binfo['periode'][0]} s.d. {binfo['periode'][1]})", "dipakai": f"{len(months)} bulan",
         "peran": "fitur hujan (sama untuk semua desa per bulan)"},
        {"data": "BANJIR_EVENT", "sumber": "inventaris sumber terbuka: BPBD Prov. Bali, BNPB, berita daring (URL per baris)",
         "tersedia": f"{len(ev_all)} baris desa-hari, {ev_all['tanggal'].nunique()} tanggal",
         "dipakai": f"{len(events)} baris desa-hari dalam periode hujan -> {int(panel['banjir'].sum())} desa-bulan banjir", "peran": "label"},
        {"data": "ADMIN_MASTER", "sumber": "basis data tesis (diserahkan peneliti)", "tersedia": "43 desa/kelurahan",
         "dipakai": f"{len(static)} desa/kelurahan Kec. {KECAMATAN}", "peran": "unit analisis, luas"},
        {"data": "DEM_SLOPE", "sumber": "basis data tesis (diserahkan peneliti; hasil QGIS dari DEMNAS)", "tersedia": "43",
         "dipakai": f"{len(static)}", "peran": "fitur fisik: elevasi rata-rata, elevasi minimum, lereng rata-rata"},
        {"data": "KELURAHAN_SUNGAI + SUNGAI", "sumber": "basis data tesis (diserahkan peneliti)", "tersedia": "43 desa, 10 sungai",
         "dipakai": f"{len(static)} desa", "peran": "fitur fisik: jarak ke sungai terdekat"},
        {"data": "PENDUDUK_BPS", "sumber": "basis data tesis (diserahkan peneliti)", "tersedia": "43", "dipakai": f"{len(static)}",
         "peran": "paparan (bukan fitur model)"},
        {"data": "FASILITAS", "sumber": "basis data tesis (diserahkan peneliti)", "tersedia": "30 titik",
         "dipakai": f"{len(fas)} titik di Kec. {KECAMATAN}", "peran": "paparan (bukan fitur model)"},
        {"data": "DAMPAK_BANJIR", "sumber": "-", "tersedia": "belum ada data dampak nyata per kejadian", "dipakai": "0",
         "peran": "tidak dipakai"},
    ])
    ringkasan.to_csv(out / "01_ringkasan_data.csv", index=False)
    static.round(2).to_csv(out / "02_data_statis_desa.csv", index=False)
    plausibility_check(static).to_csv(out / "03_cek_kewajaran_data_statis.csv", index=False)
    panel.to_csv(out / "04_panel_desa_bulan.csv", index=False)
    per_desa = panel.groupby(["id_wilayah", "kelurahan"])["banjir"].sum().rename("bulan_banjir").reset_index()
    per_desa = per_desa.merge(static[["id_wilayah"] + PHYS_FEATURES], on="id_wilayah")
    per_desa.to_csv(out / "05_banjir_per_desa.csv", index=False)
    log(per_desa.to_string(index=False))

    # ---- EDA visual
    figs = []
    fig, ax = plt.subplots(figsize=(10, 3.8))
    heat = panel.pivot(index="kelurahan", columns="bulan", values="banjir")
    heat = heat.loc[heat.sum(axis=1).sort_values().index]
    ax.imshow(heat.values, aspect="auto", cmap="Reds", vmin=0, vmax=1.3)
    ax.set_yticks(range(len(heat)), heat.index, fontsize=8)
    ax.set_xticks(range(len(heat.columns)), [pd.Timestamp(c).strftime("%Y-%m") for c in heat.columns], rotation=90, fontsize=7)
    ax2 = ax.twinx(); ax2.plot(range(len(months)), rr.values, color=plots.BLUE, lw=1.5, marker="o", ms=3)
    ax2.set_ylabel("hujan bulanan (mm)", color=plots.BLUE); ax2.spines["top"].set_visible(False)
    ax.set_title("Bulan banjir per desa/kelurahan (kotak merah) dan hujan bulanan (garis biru)")
    figs.append(plots._save(fig, fig_dir, "eda1_heatmap_banjir_desa_bulan.png"))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, f, lbl in zip(axes, ["elev_mean_m", "slope_mean_pct", "jarak_ke_sungai_m"],
                          ["elevasi rata-rata (m)", "lereng rata-rata (%)", "jarak ke sungai (m)"]):
        ax.scatter(per_desa[f], per_desa["bulan_banjir"], s=45, color=plots.ORANGE, edgecolor="k")
        for _, r in per_desa.iterrows():
            ax.annotate(r["kelurahan"], (r[f], r["bulan_banjir"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(lbl); ax.set_ylabel("jumlah bulan banjir")
    fig.suptitle("Faktor fisik desa vs frekuensi banjir (Denpasar Selatan)", fontsize=10); fig.tight_layout()
    figs.append(plots._save(fig, fig_dir, "eda2_faktor_fisik_vs_banjir.png"))
    figs.append(_pipeline(fig_dir, min_train_months))

    # ---- walk-forward
    specs = models(seed)
    names = BASELINES + list(specs)
    preds = []
    for i in range(min_train_months, len(months)):
        tr = panel[panel["bulan"] < months[i]]
        te = panel[panel["bulan"] == months[i]]
        for n in names:
            p, yhat = _predict(n, specs.get(n), tr, te)
            preds.append(pd.DataFrame({"bulan": te["bulan"].dt.strftime("%Y-%m").values, "id_wilayah": te["id_wilayah"].values,
                                       "kelurahan": te["kelurahan"].values, "model": n, "aktual": te["banjir"].values,
                                       "skor": np.round(p, 4), "prediksi": yhat}))
    wf = pd.concat(preds, ignore_index=True)
    wf.to_csv(out / "06_prediksi_walk_forward.csv", index=False)
    res = results_table([{"model": n, **metrics(wf[wf.model == n].aktual, wf[wf.model == n].skor, wf[wf.model == n].prediksi)} for n in names])
    res.to_csv(out / "07_metrik_walk_forward.csv", index=False)
    # holdout kronologis: latih s.d. Des 2025, uji Jan 2026 dst.; nilai 'latih' = kinerja pada data latih sendiri
    trp, tep = panel[panel["bulan"] < "2026-01-01"], panel[panel["bulan"] >= "2026-01-01"]
    hold = []
    for n in names:
        for part, dd in [("latih", trp), ("uji", tep)]:
            p, yhat = _predict(n, specs.get(n), trp, dd)
            hold.append({"partisi": part, "model": n, **metrics(dd["banjir"], p, yhat)})
    results_table(hold).to_csv(out / "13_metrik_holdout_latih_uji.csv", index=False)
    split = pd.DataFrame([{"skema": "walk-forward per bulan", "latih": f"semua desa pada bulan < m (minimal {min_train_months} bulan)",
                           "uji": f"{wf.bulan.min()} s.d. {wf.bulan.max()}", "n_baris_uji": int(len(wf) / len(names)),
                           "n_banjir_uji": int(wf[wf.model == names[0]].aktual.sum())}])
    split.to_csv(out / "08_pembagian_data.csv", index=False)
    log(split.to_string(index=False)); log(res.to_string(index=False))

    # ---- visual hasil
    best = max(list(specs), key=lambda n: res.set_index("model").loc[n, "PR_AUC"])
    show = [BASELINES[1], BASELINES[2], best]
    yt = wf[wf.model == show[0]].aktual.values
    figs.append(plots.confusion_plots(yt, {k: wf[wf.model == k].prediksi.values for k in show}, fig_dir,
                                      title=f"Confusion matrix walk-forward ({len(yt)} desa-bulan uji, {int(yt.sum())} banjir)"))
    figs[-1] = figs[-1].replace(figs[-1].with_name("hasil1_confusion_matrix_desa_bulan.png"))
    figs.append(plots.pr_curves(yt, {k: wf[wf.model == k].skor.values for k in names if k != BASELINES[0]}, fig_dir))
    figs[-1] = figs[-1].replace(figs[-1].with_name("hasil2_pr_curve_desa_bulan.png"))

    # kesalahan per desa
    per_err = wf[wf.model == best].groupby("kelurahan").apply(
        lambda d: pd.Series({"banjir_aktual": int(d.aktual.sum()), "terdeteksi": int(((d.aktual == 1) & (d.prediksi == 1)).sum()),
                             "terlewat": int(((d.aktual == 1) & (d.prediksi == 0)).sum()),
                             "alarm_palsu": int(((d.aktual == 0) & (d.prediksi == 1)).sum())}), include_groups=False).reset_index()
    per_err.to_csv(out / "09_kesalahan_per_desa.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    pe = per_err.set_index("kelurahan").sort_values("banjir_aktual")
    ax.barh(pe.index, pe["terdeteksi"], color=plots.BLUE, label="banjir terdeteksi")
    ax.barh(pe.index, pe["terlewat"], left=pe["terdeteksi"], color=plots.RED, label="banjir terlewat")
    ax.barh(pe.index, -pe["alarm_palsu"], color=plots.GREY, label="alarm palsu (ke kiri)")
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("jumlah desa-bulan")
    ax.set_title(f"Kesalahan per desa, {best} (walk-forward)", fontsize=9); ax.legend(frameon=False, fontsize=7, loc="lower right")
    figs.append(plots._save(fig, fig_dir, "hasil3_kesalahan_per_desa.png"))

    # kepentingan fitur: model terbaik dilatih pada semua data, permutation importance (PR-AUC)
    # model dengan faktor fisik dipakai untuk kepentingan fitur & peringkat desa,
    # karena model 'hujan saja' memberi peluang yang sama untuk semua desa.
    phys = "Regresi Logistik (hujan + fisik desa)"
    mdl, feats = specs[phys]
    full = clone(mdl).fit(panel[feats], panel["banjir"])
    pi = permutation_importance(full, panel[feats], panel["banjir"], scoring="average_precision", n_repeats=30, random_state=seed)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values()
    imp.rename("penurunan_PR_AUC").to_csv(out / "10_kepentingan_fitur.csv")
    figs.append(plots.feature_importance(feats, pi.importances_mean, fig_dir, f"{phys}: kepentingan fitur (semua data, interpretasi)"))
    figs[-1] = figs[-1].replace(figs[-1].with_name("hasil4_kepentingan_fitur.png"))

    # peringkat desa: peluang rata-rata pada bulan basah (>= 300 mm) di periode uji + paparan
    wet = wf[(wf.model == phys)].merge(panel.assign(bulan=panel.bulan.dt.strftime("%Y-%m"))[["bulan", "id_wilayah", "RR_bulan"]],
                                       on=["bulan", "id_wilayah"])
    wet = wet[wet["RR_bulan"] >= MONTHLY_HIGH_MM]
    rank = wet.groupby(["id_wilayah", "kelurahan"])["skor"].mean().rename("peluang_rata2_bulan_basah").reset_index()
    rank = rank.merge(static[["id_wilayah", "jumlah_penduduk", "kepadatan_penduduk_per_km2", "jumlah_fasilitas"]], on="id_wilayah")
    rank = rank.merge(per_desa[["id_wilayah", "bulan_banjir"]], on="id_wilayah").sort_values("peluang_rata2_bulan_basah", ascending=False)
    rank["peluang_rata2_bulan_basah"] = rank["peluang_rata2_bulan_basah"].round(3)
    rank["kepadatan_penduduk_per_km2"] = rank["kepadatan_penduduk_per_km2"].round(0)
    rank.to_csv(out / "11_peringkat_desa.csv", index=False)

    cfg = pd.DataFrame([{"model": k, "fitur": ", ".join(f), "parameter": {p: v for p, v in m.named_steps["model"].get_params().items()
                                                                           if p in ("C", "class_weight", "n_estimators", "max_depth", "min_samples_leaf", "random_state")}}
                        for k, (m, f) in specs.items()] + [{"model": b, "fitur": "-", "parameter": "aturan tetap"} for b in BASELINES])
    cfg.to_csv(out / "12_konfigurasi_model.csv", index=False)
    run_info = {"tanggal_run": started.isoformat(timespec="seconds"), "unit": "desa x bulan", "kecamatan": KECAMATAN, "seed": seed,
                "walk_forward_min_bulan_latih": min_train_months, "ambang": 0.5, "model_terbaik(PR-AUC walk-forward)": best,
                "model_untuk_peringkat_dan_kepentingan_fitur": phys,
                "file_bmkg": Path(bmkg_monthly_file).name, "file_data_statis": Path(static_xlsx).name, "inventaris_banjir": Path(flood_csv).name,
                "lingkungan": {"python": sys.version.split()[0], "platform": platform.platform(), "prosesor": platform.processor() or platform.machine(),
                               "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
                "gambar": [Path(f).name for f in figs]}
    (out / "00_run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"Selesai. Output: {out}")
    return {"out": out, "metrics": res, "split": split, "ringkasan": ringkasan, "static": static, "panel": panel,
            "walk_forward": wf, "rank": rank, "per_err": per_err, "importance": imp, "best": best, "figures": figs, "run_info": run_info}


def _pipeline(fig_dir, min_train):
    from matplotlib.patches import FancyBboxPatch
    steps = [("Data", "HUJAN_BMKG bulanan\nBANJIR_EVENT\nADMIN_MASTER, DEM_SLOPE\nKELURAHAN_SUNGAI\nPENDUDUK, FASILITAS"),
             ("Panel desa x bulan", "10 desa x 24 bulan\nlabel: desa banjir\npada bulan itu"),
             ("Fitur", "hujan: bulan ini, lalu,\n2 bulan, musim\nfisik: elevasi, lereng,\njarak sungai"),
             ("Walk-forward", f"latih: semua desa,\nbulan < m (min {min_train})\nuji: 10 desa bulan m"),
             ("Model", "baseline: mayoritas,\naturan >= 300 mm,\nfrekuensi historis\nML: LogReg x2, RF"),
             ("Evaluasi", "metrik, confusion,\nkesalahan per desa,\nkepentingan fitur,\nperingkat desa")]
    fig, ax = plt.subplots(figsize=(12, 2.8)); ax.axis("off")
    w, gap = 1.75, 0.28
    for i, (t, d) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1.75, boxstyle="round,pad=0.03", fc="#EAF1FB", ec=plots.BLUE))
        ax.text(x + w / 2, 1.52, t, ha="center", va="center", fontweight="bold", fontsize=9)
        ax.text(x + w / 2, 0.68, d, ha="center", va="center", fontsize=7.3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.87), xytext=(x + w + 0.02, 0.87), arrowprops=dict(arrowstyle="->", color=plots.BLUE))
    ax.set_xlim(-0.1, len(steps) * (w + gap)); ax.set_ylim(-0.1, 1.9)
    ax.set_title("Alur pipeline eksperimen desa x bulan (Denpasar Selatan)", fontsize=10)
    return plots._save(fig, fig_dir, "pipeline_desa_bulan.png")
