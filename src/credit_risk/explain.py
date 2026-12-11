"""SHAP explanations for the LightGBM model (TreeExplainer, exact for tree ensembles)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(X)
    if isinstance(vals, list):  # older API returns [class0, class1]
        vals = vals[1]
    return np.asarray(vals)


def importance(vals: np.ndarray, columns) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": list(columns), "mean_abs_shap": np.abs(vals).mean(axis=0)})
    imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def reason_codes(vals: np.ndarray, X: pd.DataFrame, row: int, k: int = 3) -> list[tuple[str, float, float]]:
    """Top-k features pushing one applicant's risk UP (adverse-action style reasons)."""
    order = np.argsort(-vals[row])[:k]
    return [(X.columns[i], float(X.iloc[row, i]), float(vals[row, i])) for i in order if vals[row, i] > 0]
