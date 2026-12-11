"""Matplotlib charts. All figures are written to figures/ at 160 dpi."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

NAVY, BLUE, GOLD, RED, GREY = "#0f2f4f", "#176b9c", "#c9a227", "#c0533a", "#9aa5b1"
plt.rcParams.update({"figure.dpi": 160, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10.5})


def _save(fig, path: pathlib.Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def eda(df: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    s = df["PAY_1"].clip(upper=4)
    t = df.groupby(s)["default"].agg(["mean", "size"])
    labels = {-2: "No use", -1: "Paid\nin full", 0: "Revolving", 1: "1 mo\nlate", 2: "2 mo\nlate", 3: "3 mo\nlate", 4: "4+ mo\nlate"}
    ax = axes[0]
    bars = ax.bar([labels[i] for i in t.index], t["mean"] * 100, color=[BLUE] * 3 + [RED] * (len(t) - 3))
    for b, n in zip(bars, t["size"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"n={n:,}", ha="center", fontsize=7, color=GREY)
    ax.axhline(df["default"].mean() * 100, ls="--", color=GOLD, lw=1)
    ax.set_ylabel("October default rate (%)"); ax.set_title("Default rate by September repayment status")
    util = (df["BILL_AMT1"] / df["LIMIT_BAL"]).clip(-0.1, 1.2)
    buckets = pd.cut(util, [-np.inf, 0, 0.25, 0.5, 0.75, 1.0, np.inf], labels=["<=0", "0-25%", "25-50%", "50-75%", "75-100%", ">100%"])
    t2 = df.groupby(buckets, observed=True)["default"].mean() * 100
    ax = axes[1]
    ax.bar(t2.index.astype(str), t2.values, color=NAVY)
    ax.axhline(df["default"].mean() * 100, ls="--", color=GOLD, lw=1, label="Portfolio average")
    ax.set_title("Default rate by September utilisation (bill / limit)"); ax.set_ylabel("%"); ax.legend(frameon=False)
    _save(fig, path)


def iv_bar(iv: pd.Series, selected, path):
    fig, ax = plt.subplots(figsize=(7, 5.2))
    iv = iv.sort_values()
    colors = [NAVY if f in selected else GREY for f in iv.index]
    ax.barh(iv.index, iv.values, color=colors)
    for x, lab in [(0.02, "weak"), (0.1, "medium"), (0.3, "strong")]:
        ax.axvline(x, ls=":", color=GOLD, lw=1); ax.text(x, len(iv) - 0.3, lab, fontsize=7, color=GOLD)
    ax.set_xlabel("Information Value (train)"); ax.set_title("Feature Information Value (dark = in final scorecard)")
    _save(fig, path)


def roc_ks(y, preds: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = [GREY, NAVY]
    for (name, p), c in zip(preds.items(), colors):
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score
        axes[0].plot(fpr, tpr, color=c, lw=1.8, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=GREY, lw=0.8)
    axes[0].set_xlabel("False positive rate (good customers declined)"); axes[0].set_ylabel("True positive rate (defaults caught)")
    axes[0].set_title("ROC curve, held-out test set"); axes[0].legend(frameon=False, loc="lower right")
    name, p = list(preds.items())[-1]
    order = np.argsort(p)
    ys = np.asarray(y)[order]
    cum_bad = np.cumsum(ys) / ys.sum(); cum_good = np.cumsum(1 - ys) / (1 - ys).sum()
    x = np.arange(1, len(ys) + 1) / len(ys)
    k = np.argmax(cum_good - cum_bad)
    axes[1].plot(x, cum_good, color=BLUE, label="Cumulative goods"); axes[1].plot(x, cum_bad, color=RED, label="Cumulative bads")
    axes[1].vlines(x[k], cum_bad[k], cum_good[k], color=GOLD, lw=2, label=f"KS = {cum_good[k]-cum_bad[k]:.3f}")
    axes[1].set_xlabel("Share of applicants, sorted from lowest to highest PD"); axes[1].set_title(f"KS separation: {name}")
    axes[1].legend(frameon=False)
    _save(fig, path)


def calibration(tables: dict, path):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for (name, t), c in zip(tables.items(), [GREY, NAVY]):
        ax.plot(t["mean_pd"] * 100, t["observed"] * 100, "o-", color=c, label=name, ms=4)
    lim = max(max(t["observed"].max(), t["mean_pd"].max()) for t in tables.values()) * 100 + 3
    ax.plot([0, lim], [0, lim], ls="--", color=GREY, lw=0.8, label="Perfect calibration")
    ax.set_xlabel("Mean predicted PD in decile (%)"); ax.set_ylabel("Observed default rate (%)")
    ax.set_title("Calibration by PD decile, test set"); ax.legend(frameon=False)
    _save(fig, path)


def profit(curves: dict, best: dict, path, approve_all: float):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, ((name, c), col) in enumerate(zip(curves.items(), [GREY, NAVY])):
        ax.plot(c["cutoff_pd"] * 100, c["realised_profit"] / 1e6, color=col, lw=1.8, label=name)
        b = best[name]
        row = c.loc[(c["cutoff_pd"] - b).abs().idxmin()]
        ax.scatter([b * 100], [row["realised_profit"] / 1e6], color=col, zorder=5)
        ax.text(40, 14 - 4 * i, f"\u25CF {name.split(' (')[0]} best cutoff: PD {b:.1%}, approve {row['approval_rate']:.0%}, "
                f"profit NT${row['realised_profit']/1e6:,.1f}M", fontsize=8, color=col)
    ax.axhline(approve_all / 1e6, ls="--", color=RED, lw=1, label=f"Approve everyone (NT${approve_all/1e6:,.1f}M)")
    ax.set_xlabel("PD cutoff (approve if predicted PD <= cutoff), %"); ax.set_ylabel("Realised profit on test set, NT$ millions")
    ax.set_title("Approval-threshold profit curve (cutoff chosen on validation, shown on test)")
    ax.set_xlim(0, 100); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.75))
    _save(fig, path)


def confusion(cm: dict, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    m = np.array([[cm["tn_approved_good"], cm["fp_declined_good"]], [cm["fn_approved_bad"], cm["tp_declined_bad"]]])
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}\n({m[i, j]/m.sum():.1%})", ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else NAVY)
    ax.set_xticks([0, 1], ["Approved", "Declined"]); ax.set_yticks([0, 1], ["Did not default", "Defaulted"])
    ax.set_title(f"Confusion matrix at PD cutoff {cm['threshold']:.1%}")
    ax.spines[:].set_visible(False)
    _save(fig, path)


def shap_bar(imp: pd.DataFrame, path, top: int = 12):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    d = imp.head(top).iloc[::-1]
    ax.barh(d["feature"], d["mean_abs_shap"], color=NAVY)
    ax.set_xlabel("Mean |SHAP value| (log-odds of default), test set"); ax.set_title("What drives the LightGBM PD")
    _save(fig, path)


def shap_beeswarm(vals, X, path):
    import shap
    shap.summary_plot(vals, X, show=False, max_display=12, plot_size=(7.5, 5))
    fig = plt.gcf(); plt.title("SHAP summary: each dot is one test-set customer", fontsize=10.5, fontweight="bold")
    _save(fig, path)


def fairness(table: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    t = table.reset_index(drop=True)
    ylabels = [f"{a.replace('_BAND','')}: {g}" for a, g in zip(t["attribute"], t["group"])]
    y = np.arange(len(t))[::-1]
    ax.barh(y + 0.2, t["approval_rate"] * 100, 0.4, color=NAVY, label="Approval rate")
    ax.barh(y - 0.2, t["observed_default_rate"] * 100, 0.4, color=RED, label="Observed default rate")
    ax.set_yticks(y, ylabels, fontsize=7.5); ax.set_xlabel("%")
    ax.set_title("Decision outcomes by group (attributes NOT used by the model), test set"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    _save(fig, path)
