"""Reproducible end-to-end pipeline: data -> features -> scorecard & LightGBM -> evaluation ->
expected loss & profit-maximising cutoff -> SHAP -> fairness audit -> charts, tables, report.

Usage:  python scripts/download_data.py && python main.py
Outputs: results/ (CSV/JSON), figures/ (PNG), reports/REPORT.md
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
from credit_risk import business, data, explain, fairness, features, gbm, metrics, plots, report  # noqa: E402
from credit_risk.scorecard import Scorecard  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = pathlib.Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"


def main() -> dict:
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    full = data.clean(data.load_raw())
    train, val, test = data.split(full)
    y_tr, y_va, y_te = (d[data.TARGET] for d in (train, val, test))
    out: dict = {"data": data.describe(full),
                 "split": {k: {"rows": len(d), "default_rate": float(d[data.TARGET].mean())}
                           for k, d in [("train", train), ("validation", val), ("test", test)]}}

    # ---- EDA ---------------------------------------------------------------------------------
    plots.eda(full, FIG / "01_eda_default_drivers.png")
    eda = full.groupby("PAY_1")[data.TARGET].agg(default_rate="mean", n="size")
    eda.to_csv(RES / "eda_default_by_sept_status.csv")

    # ---- Features (row-level, no target) ----------------------------------------------------
    X_tr, X_va, X_te = (features.engineer(d) for d in (train, val, test))
    out["n_features"] = X_tr.shape[1]

    # ---- Scorecard baseline -----------------------------------------------------------------
    sc = Scorecard(non_monotone=features.FEATURES_NOT_TO_BIN_MONOTONICALLY).fit(X_tr, y_tr)
    sc.iv_.rename("iv").to_csv(RES / "information_value.csv")
    sc.points_table().to_csv(RES / "scorecard_points.csv", index=False)
    pd.Series(sc.dropped_, name="reason").to_csv(RES / "scorecard_dropped_features.csv")
    out["scorecard"] = {"selected": sc.selected_, "n_selected": len(sc.selected_),
                        "pdo": sc.pdo, "base_score": sc.base_score, "base_odds": sc.base_odds}
    plots.iv_bar(sc.iv_, sc.selected_, FIG / "02_information_value.png")

    # ---- LightGBM challenger ----------------------------------------------------------------
    lgbm, grid = gbm.select_and_fit(X_tr, y_tr, X_va, y_va)
    grid.to_csv(RES / "lgbm_grid.csv", index=False)
    best_params = {k: grid.iloc[0][k] for k in gbm.GRID}
    best_params = {k: (int(v) if k != "learning_rate" else float(v)) for k, v in best_params.items()}
    cv = gbm.cv_auc(best_params, int(lgbm.best_iteration_), X_tr, y_tr)
    out["lgbm"] = {"params": best_params, "best_iteration": int(lgbm.best_iteration_),
                   "train_cv_auc_mean": float(np.mean(cv)), "train_cv_auc_std": float(np.std(cv)), "cv_folds": cv}

    preds = {
        "Scorecard (WoE logistic)": {"val": sc.predict_proba(X_va), "test": sc.predict_proba(X_te)},
        "LightGBM": {"val": lgbm.predict_proba(X_va)[:, 1], "test": lgbm.predict_proba(X_te)[:, 1]},
    }

    # ---- Evaluation -------------------------------------------------------------------------
    rows = []
    for name, p in preds.items():
        for split_name, key, y in [("validation", "val", y_va), ("test", "test", y_te)]:
            rows.append({"model": name, "split": split_name, **metrics.summary(y, p[key])})
    perf = pd.DataFrame(rows); perf.to_csv(RES / "model_performance.csv", index=False)
    out["performance"] = perf.to_dict("records")
    p_sc, p_gb = preds["Scorecard (WoE logistic)"]["test"], preds["LightGBM"]["test"]
    out["bootstrap"] = {"lgbm_auc_ci": metrics.bootstrap_auc(y_te, p_gb),
                        "scorecard_auc_ci": metrics.bootstrap_auc(y_te, p_sc),
                        "auc_diff_lgbm_minus_scorecard_ci": metrics.bootstrap_auc(y_te, p_gb, p_sc)}
    cal = {n: metrics.calibration_table(y_te, p["test"]) for n, p in preds.items()}
    pd.concat(cal, names=["model"]).to_csv(RES / "calibration_deciles.csv")
    plots.roc_ks(y_te, {n: p["test"] for n, p in preds.items()}, FIG / "03_roc_ks.png")
    plots.calibration(cal, FIG / "04_calibration.png")

    # ---- Business decision: EL and profit curve ---------------------------------------------
    A = business.Assumptions()
    ead_va = business.exposure_at_default(val["LIMIT_BAL"], val["BILL_AMT1"], A.ccf)
    ead_te = business.exposure_at_default(test["LIMIT_BAL"], test["BILL_AMT1"], A.ccf)
    out["assumptions"] = {"lgd": A.lgd, "ccf": A.ccf, "margin": A.margin, "break_even_pd": A.break_even_pd()}
    curves_te, best, decisions = {}, {}, []
    for name, p in preds.items():
        cv_curve = business.profit_curve(p["val"], y_va, ead_va, A)
        cut = business.best_cutoff(cv_curve)  # chosen on validation only
        best[name] = cut
        curves_te[name] = business.profit_curve(p["test"], y_te, ead_te, A)
        curves_te[name].to_csv(RES / f"profit_curve_test_{'lgbm' if 'Light' in name else 'scorecard'}.csv", index=False)
        decisions.append({"model": name, **business.evaluate_cutoff(p["test"], y_te, ead_te, cut, A)})
        # also evaluate the theoretical break-even rule for comparison
        decisions.append({"model": name + " @ break-even PD", **business.evaluate_cutoff(p["test"], y_te, ead_te, A.break_even_pd(), A)})
    dec = pd.DataFrame(decisions); dec.to_csv(RES / "business_decisions_test.csv", index=False)
    out["decisions"] = dec.to_dict("records")
    approve_all = float(dec.iloc[0]["approve_all_profit"])
    sc_name = "Scorecard (WoE logistic)"
    out["profit_diff_lgbm_minus_scorecard"] = business.bootstrap_profit_diff(
        y_te, ead_te, preds["LightGBM"]["test"], best["LightGBM"], preds[sc_name]["test"], best[sc_name], A)
    plots.profit(curves_te, best, FIG / "05_profit_curve.png", approve_all)

    sens = []
    for lgd in [0.45, 0.75, 0.90]:
        for margin in [0.05, 0.10, 0.15]:
            a = business.Assumptions(lgd=lgd, ccf=A.ccf, margin=margin)
            cut = business.best_cutoff(business.profit_curve(preds["LightGBM"]["val"], y_va, ead_va, a))
            r = business.evaluate_cutoff(preds["LightGBM"]["test"], y_te, ead_te, cut, a)
            sens.append({"lgd": lgd, "margin": margin, "break_even_pd": a.break_even_pd(), **r})
    pd.DataFrame(sens).to_csv(RES / "business_sensitivity_lgbm.csv", index=False)
    out["sensitivity"] = sens

    cm = metrics.confusion_at(y_te, p_gb, best["LightGBM"])
    out["confusion_business"] = cm
    out["confusion_at_0.5"] = metrics.confusion_at(y_te, p_gb, 0.5)
    plots.confusion(cm, FIG / "06_confusion_matrix.png")

    # ---- SHAP -------------------------------------------------------------------------------
    vals = explain.shap_values(lgbm, X_te)
    imp = explain.importance(vals, X_te.columns); imp.to_csv(RES / "shap_importance.csv", index=False)
    out["shap_top"] = imp.head(8).to_dict("records")
    plots.shap_bar(imp, FIG / "07_shap_importance.png")
    plots.shap_beeswarm(vals, X_te, FIG / "08_shap_beeswarm.png")
    hi = int(np.argmax(p_gb))
    out["example_reason_codes"] = {"pd": float(p_gb[hi]), "reasons": explain.reason_codes(vals, X_te, hi)}

    # ---- Fairness audit ---------------------------------------------------------------------
    fair = fairness.audit(test[data.SENSITIVE_COLS], y_te, p_gb, best["LightGBM"])
    fair.to_csv(RES / "fairness_audit.csv", index=False)
    out["fairness"] = fair.to_dict("records")
    plots.fairness(fair, FIG / "09_fairness.png")

    (RES / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    report.write(out, ROOT / "reports" / "REPORT.md")
    print(report.headline(out))
    return out


if __name__ == "__main__":
    main()
