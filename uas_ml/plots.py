"""plots.py — visual EDA, diagram pipeline, dan visual hasil (matplotlib, tanpa tampilan layar)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from .config import DESA_DENPASAR_SELATAN, HEAVY_RAIN_MM

BLUE, ORANGE, GREY, RED = "#2E6DB4", "#E08A1E", "#8C8C8C", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p)
    plt.close(fig)
    return p


def eda_timeseries(wx, lab, split_dates, out):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(wx.index, wx["RR"].fillna(0), width=1.0, color=BLUE, label="Curah hujan harian RR (mm)")
    ax.axhline(HEAVY_RAIN_MM, color=GREY, ls="--", lw=1, label=f"Batas hujan lebat {HEAVY_RAIN_MM:.0f} mm")
    fd = lab.index[lab["banjir"] == 1]
    ymax = max(np.nanmax(wx["RR"].to_numpy()) if wx["RR"].notna().any() else 1, HEAVY_RAIN_MM) * 1.08
    ax.scatter(fd, np.full(len(fd), ymax), marker="v", color=RED, s=45, zorder=5, label="Hari banjir Denpasar Selatan (inventaris)")
    for d, txt in zip(split_dates, ["validasi", "uji"]):
        ax.axvline(pd.Timestamp(d), color="k", lw=1)
        ax.text(pd.Timestamp(d), ymax * 0.93, f" awal {txt}", fontsize=8, va="top")
    ax.set_ylabel("mm/hari"); ax.set_ylim(0, ymax * 1.06)
    ax.set_title("Curah hujan harian stasiun BMKG dan hari banjir Denpasar Selatan")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False, ncol=3)
    return _save(fig, out, "eda1_timeseries_hujan_banjir.png")


def eda_rain_by_class(X, y, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    col = "RR_t" if "RR_t" in X.columns else "RR_lag1"
    v0 = X.loc[y == 0, col].dropna(); v1 = X.loc[y == 1, col].dropna()
    bins = np.r_[0, np.logspace(-0.5, np.log10(max(v0.max() if len(v0) else 1, v1.max() if len(v1) else 1, 10) + 1), 30)]
    axes[0].hist(v0, bins=bins, color=GREY, alpha=0.8, label=f"tidak banjir (n={len(v0)})")
    axes[0].hist(v1, bins=bins, color=RED, alpha=0.9, label=f"banjir (n={len(v1)})")
    axes[0].set_xscale("symlog", linthresh=1); axes[0].set_yscale("log")
    axes[0].set_xlabel(f"{col} (mm, skala symlog)"); axes[0].set_ylabel("jumlah hari (log)")
    axes[0].legend(frameon=False, fontsize=8); axes[0].set_title("Distribusi curah hujan per kelas")
    c2 = "RR_sum3" if "RR_sum3" in X.columns else "RR_lag2"
    axes[1].scatter(X.loc[y == 0, col], X.loc[y == 0, c2], s=8, color=GREY, alpha=0.5, label="tidak banjir")
    axes[1].scatter(X.loc[y == 1, col], X.loc[y == 1, c2], s=40, color=RED, edgecolor="k", label="banjir")
    axes[1].axvline(HEAVY_RAIN_MM, color=GREY, ls="--", lw=1)
    axes[1].set_xlabel(f"{col} (mm)"); axes[1].set_ylabel(f"{c2} (mm)"); axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("Hujan hari ini vs akumulasi")
    fig.tight_layout()
    return _save(fig, out, "eda2_distribusi_hujan_per_kelas.png")


def eda_monthly(wx, lab, out):
    m = pd.DataFrame({"RR": wx["RR"], "banjir": lab["banjir"]}).resample("MS").agg({"RR": "sum", "banjir": "sum"})
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.bar(m.index, m["RR"], width=25, color=BLUE, alpha=0.85, label="Total hujan bulanan (mm)")
    ax.set_ylabel("mm/bulan")
    ax2 = ax.twinx(); ax2.plot(m.index, m["banjir"], "o-", color=RED, label="Jumlah hari banjir")
    ax2.set_ylabel("hari banjir"); ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, max(1, m["banjir"].max()) + 1)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Pola musiman: hujan bulanan dan hari banjir")
    return _save(fig, out, "eda3_bulanan.png")


def eda_desa(events, out):
    cnt = events.groupby("desa_kelurahan")["tanggal"].nunique().reindex(DESA_DENPASAR_SELATAN).fillna(0).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(cnt.index, cnt.values, color=[RED if v == cnt.max() else ORANGE for v in cnt.values])
    for i, v in enumerate(cnt.values):
        ax.text(v + 0.05, i, f"{int(v)}", va="center", fontsize=8)
    ax.set_xlabel("jumlah hari banjir yang dilaporkan")
    ax.set_title("Hari banjir per desa/kelurahan, Denpasar Selatan\n(inventaris sumber terbuka)")
    return _save(fig, out, "eda4_banjir_per_desa.png")


def pipeline_diagram(out, mode, target):
    steps = [
        ("Data nyata", "BMKG Data Online\n(hujan harian)\n+ inventaris banjir\n(BPBD/BNPB/berita)"),
        ("Pembersihan", "kode 8888/9999 -> NaN\nlengkapi tanggal\nlabel harian banjir"),
        ("Fitur", "RR(t), lag RR,\njumlah 3/7/14/30 hari,\ncuaca t-1, musim\n(data masa lalu saja)"),
        ("Split kronologis", "latih | validasi | uji\n(tidak diacak)"),
        ("Model", "baseline: mayoritas,\naturan 50 mm, klimatologi\nML: LogReg, RF, HGB"),
        ("Evaluasi", "ambang dari validasi\nmetrik di data uji\nconfusion matrix"),
    ]
    fig, ax = plt.subplots(figsize=(12, 2.6)); ax.axis("off")
    w, gap = 1.75, 0.3
    for i, (t, d) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1.6, boxstyle="round,pad=0.03", fc="#EAF1FB", ec=BLUE))
        ax.text(x + w / 2, 1.38, t, ha="center", va="center", fontweight="bold", fontsize=9)
        ax.text(x + w / 2, 0.62, d, ha="center", va="center", fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.8), xytext=(x + w + 0.02, 0.8), arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.set_xlim(-0.1, len(steps) * (w + gap)); ax.set_ylim(-0.1, 1.8)
    ax.set_title(f"Alur pipeline eksperimen (target: {target}, mode: {mode})", fontsize=10)
    return _save(fig, out, "pipeline.png")


def confusion_plots(y_true, preds: dict, out, title="Confusion matrix pada data uji"):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.2))
    axes = np.atleast_1d(axes)
    for ax, (name, p) in zip(axes, preds.items()):
        ConfusionMatrixDisplay.from_predictions(y_true, p, labels=[0, 1], display_labels=["tidak", "banjir"],
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name, fontsize=9)
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    return _save(fig, out, "hasil1_confusion_matrix_uji.png")


def test_timeline(dates, y_true, probs: dict, thresholds: dict, out):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for (name, p), c in zip(probs.items(), [BLUE, ORANGE, "#2CA02C", "#9467BD"]):
        ax.plot(dates, p, lw=1, color=c, label=f"{name} (ambang {thresholds[name]:.2f})")
        ax.axhline(thresholds[name], color=c, ls=":", lw=0.8)
    pos = np.asarray(y_true) == 1
    ax.scatter(np.asarray(dates)[pos], np.ones(pos.sum()) * 1.02, marker="v", color=RED, s=50, label="banjir aktual", zorder=5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("skor/peluang prediksi")
    ax.set_title("Prediksi harian pada periode uji vs kejadian aktual"); ax.legend(frameon=False, fontsize=8, ncol=2)
    return _save(fig, out, "hasil2_timeline_uji.png")


def pr_curves(y_true, probs: dict, out):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    if np.sum(y_true) == 0:
        ax.text(0.5, 0.5, "Tidak ada kasus positif\ndi data uji", ha="center"); ax.axis("off")
    else:
        for name, p in probs.items():
            pr, rc, _ = precision_recall_curve(y_true, p)
            ax.step(rc, pr, where="post", label=name)
        ax.axhline(np.mean(y_true), color=GREY, ls="--", lw=1, label=f"prevalensi = {np.mean(y_true):.3f}")
        ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Kurva precision-recall (uji)")
    return _save(fig, out, "hasil3_pr_curve_uji.png")


def feature_importance(names, importances, out, title):
    s = pd.Series(importances, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(s) + 1))
    ax.barh(s.index, s.values, color=BLUE)
    ax.set_xlabel("penurunan PR-AUC rata-rata (permutation importance)"); ax.set_title(title, fontsize=9)
    return _save(fig, out, "hasil4_feature_importance.png")
