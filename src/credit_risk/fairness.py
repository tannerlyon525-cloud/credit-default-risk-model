"""Group-level audit of a decision rule on sensitive attributes that were excluded from the model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other/unknown"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other/unknown"},
}


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [0, 29, 39, 49, 200], labels=["21-29", "30-39", "40-49", "50+"]).astype(str)


def audit(sensitive: pd.DataFrame, y, pd_, cutoff: float) -> pd.DataFrame:
    df = sensitive.copy()
    df["AGE_BAND"] = age_band(df["AGE"])
    df["y"] = np.asarray(y)
    df["pd"] = np.asarray(pd_)
    df["approved"] = df["pd"] <= cutoff
    rows = []
    for attr in ["SEX", "AGE_BAND", "EDUCATION", "MARRIAGE"]:
        overall_best = None
        groups = []
        for g, sub in df.groupby(attr):
            goods = sub[sub["y"] == 0]
            groups.append({
                "attribute": attr,
                "group": LABELS.get(attr, {}).get(g, g),
                "n": len(sub),
                "observed_default_rate": sub["y"].mean(),
                "mean_pd": sub["pd"].mean(),
                "approval_rate": sub["approved"].mean(),
                "good_customer_approval_rate": goods["approved"].mean(),  # equal-opportunity view
                "auc": roc_auc_score(sub["y"], sub["pd"]) if sub["y"].nunique() == 2 else np.nan,
            })
        top = max(r["approval_rate"] for r in groups)
        for r in groups:
            r["adverse_impact_ratio"] = r["approval_rate"] / top  # four-fifths rule flags < 0.8
        rows.extend(groups)
    return pd.DataFrame(rows)
