"""LightGBM challenger model with validation-based model selection and early stopping."""
from __future__ import annotations

import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

BASE_PARAMS = dict(objective="binary", n_estimators=3000, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=42, n_jobs=4)
GRID = {"learning_rate": [0.03], "num_leaves": [7, 15, 31], "min_child_samples": [50, 200]}


def fit_early_stopped(params: dict, X_tr, y_tr, X_va, y_va) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**{**BASE_PARAMS, **params})
    model.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,), eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def select_and_fit(X_tr, y_tr, X_va, y_va) -> tuple[lgb.LGBMClassifier, pd.DataFrame]:
    """Small grid; each candidate early-stops on validation AUC. Test data is never seen here."""
    rows, best = [], None
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        params = dict(zip(keys, values))
        m = fit_early_stopped(params, X_tr, y_tr, X_va, y_va)
        auc = roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])
        rows.append({**params, "best_iteration": m.best_iteration_, "val_auc": auc})
        if best is None or auc > best[0]:
            best = (auc, m)
    return best[1], pd.DataFrame(rows).sort_values("val_auc", ascending=False)


def cv_auc(params: dict, n_estimators: int, X: pd.DataFrame, y: pd.Series, folds: int = 5, seed: int = 42) -> list[float]:
    """5-fold stratified CV on the training set at a fixed tree count (stability check)."""
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    out = []
    for tr, va in skf.split(X, y):
        m = lgb.LGBMClassifier(**{**BASE_PARAMS, **params, "n_estimators": n_estimators})
        m.fit(X.iloc[tr], y.iloc[tr])
        out.append(float(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1])))
    return out
