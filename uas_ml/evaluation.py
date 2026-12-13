"""evaluation.py — metrik klasifikasi untuk data sangat tidak seimbang."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)


def metrics(y_true, prob, pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    prob = np.asarray(prob, dtype=float)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)), "n_positif": int(y_true.sum()),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, pred) if both else np.nan,
        "false_alarm_rate": fp / (fp + tn) if (fp + tn) else np.nan,
        "ROC_AUC": roc_auc_score(y_true, prob) if both else np.nan,
        "PR_AUC": average_precision_score(y_true, prob) if y_true.sum() else np.nan,
        "Brier": brier_score_loss(y_true, prob) if both else np.nan,
    }


def best_threshold(y_true, prob, grid=None) -> tuple[float, str]:
    """Ambang yang memaksimalkan F1 pada data validasi. Bila validasi tanpa kasus positif,
    kembali ke 0.5 dan beri catatan (ambang tidak dapat disetel)."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0:
        return 0.5, "validasi tanpa kasus positif -> ambang 0.5"
    grid = np.unique(np.r_[np.linspace(0.02, 0.98, 49), np.quantile(prob, np.linspace(0.5, 0.999, 40))]) if grid is None else grid
    scores = [(f1_score(y_true, (prob >= t).astype(int), zero_division=0), -abs(t - 0.5), t) for t in grid]
    f1, _, t = max(scores)
    return float(t), f"ambang dipilih di validasi (F1 validasi = {f1:.3f})"


def results_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    num = ["precision", "recall", "F1", "balanced_acc", "false_alarm_rate", "ROC_AUC", "PR_AUC", "Brier"]
    df[num] = df[num].astype(float).round(4)
    return df
