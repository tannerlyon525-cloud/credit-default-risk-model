"""Discrimination, calibration and confusion metrics used in credit risk validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, roc_auc_score, roc_curve)


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: max gap between cumulative score distributions of bads and goods."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return df.groupby("bin").agg(mean_pd=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    t = calibration_table(y, p, n_bins)
    return float((t["n"] * (t["mean_pd"] - t["observed"]).abs()).sum() / t["n"].sum())


def summary(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y, p),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "mean_pd": float(np.mean(p)),
        "observed_default_rate": float(np.mean(y)),
    }


def confusion_at(y, p, threshold: float) -> dict:
    """Decline if PD > threshold. Positive class = default."""
    pred = (np.asarray(p) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn_approved_good": int(tn), "fp_declined_good": int(fp),
        "fn_approved_bad": int(fn), "tp_declined_bad": int(tp),
        "approval_rate": float((pred == 0).mean()),
        "recall_defaults_caught": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "precision_of_declines": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "default_rate_in_approved": float(fn / (tn + fn)) if tn + fn else float("nan"),
    }


def bootstrap_auc(y, p_a, p_b=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """Percentile bootstrap CI for AUC (or the paired AUC difference a - b)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p_a = np.asarray(p_a)
    p_b = None if p_b is None else np.asarray(p_b)
    stats = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        s = roc_auc_score(y[idx], p_a[idx])
        if p_b is not None:
            s -= roc_auc_score(y[idx], p_b[idx])
        stats.append(s)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi), "n_boot": len(stats)}
