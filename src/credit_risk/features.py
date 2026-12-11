"""Row-level feature engineering.

Every feature is a deterministic function of one customer's own April-September 2005 history.
No feature uses the target, other customers' outcomes, or statistics fitted on the full sample,
so applying these functions before the train/validation/test split cannot leak labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BILL_COLS, PAYAMT_COLS, STATUS_COLS


def _safe_div(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full_like(num, np.nan, dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready feature frame (no sensitive attributes, no target)."""
    out = pd.DataFrame(index=df.index)
    limit = df["LIMIT_BAL"].astype(float)
    status = df[STATUS_COLS].to_numpy()
    bills = df[BILL_COLS].to_numpy(dtype=float)
    pays = df[PAYAMT_COLS].to_numpy(dtype=float)

    out["limit_bal"] = limit
    # Repayment status: -2 no consumption, -1 paid in full, 0 revolving (min paid), k>=1 = k months late.
    for i, c in enumerate(STATUS_COLS, start=1):
        out[f"status_m{i}"] = df[c]
    out["max_delinq_6m"] = np.clip(status, 0, None).max(axis=1)
    out["months_delinq_6m"] = (status > 0).sum(axis=1)
    out["max_delinq_3m"] = np.clip(status[:, :3], 0, None).max(axis=1)
    out["months_paid_full_6m"] = (status == -1).sum(axis=1)
    out["delinq_trend"] = status[:, 0] - status[:, 2]  # Sep minus Jul status (worsening > 0)

    # Utilisation: statement balance relative to the credit line.
    util = bills / limit.to_numpy()[:, None]
    out["util_m1"] = util[:, 0]
    out["util_avg_6m"] = util.mean(axis=1)
    out["util_max_6m"] = util.max(axis=1)
    out["util_change_6m"] = util[:, 0] - util[:, 5]
    out["bill_m1"] = bills[:, 0]
    out["over_limit_months"] = (util > 1.0).sum(axis=1)

    # Payment behaviour: payment in month k settles the statement from month k+1 (one month earlier).
    prev_bills = bills[:, 1:]
    pay_ratio = _safe_div(pays[:, :5], prev_bills)
    pay_ratio = np.clip(pay_ratio, 0, 2)  # cap overpayment/refund noise
    out["pay_ratio_m1"] = pay_ratio[:, 0]
    # NaN where no prior bill was positive (nothing to repay); tree model and WoE binner treat NaN as its own state.
    valid = ~np.isnan(pay_ratio)
    sums = np.where(valid, pay_ratio, 0).sum(axis=1)
    counts = valid.sum(axis=1)
    out["pay_ratio_avg_5m"] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    out["pay_amt_m1"] = pays[:, 0]
    out["pay_amt_avg_6m"] = pays.mean(axis=1)
    out["zero_pay_months_6m"] = (pays == 0).sum(axis=1)
    out["pay_to_limit_6m"] = pays.sum(axis=1) / limit.to_numpy()
    return out


FEATURES_NOT_TO_BIN_MONOTONICALLY = {f"status_m{i}" for i in range(1, 7)}
