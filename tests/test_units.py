"""Unit tests on small synthetic fixtures (fixture values are not research data)."""
import numpy as np
import pandas as pd
import pytest

from credit_risk import business, features, metrics, woe
from credit_risk.data import BILL_COLS, PAYAMT_COLS, SENSITIVE_COLS, STATUS_COLS, TARGET


def _toy_accounts(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"LIMIT_BAL": rng.choice([10_000, 50_000, 200_000], n)})
    for c in STATUS_COLS:
        df[c] = rng.integers(-2, 4, n)
    for c in BILL_COLS:
        df[c] = rng.integers(-1_000, 60_000, n)
    for c in PAYAMT_COLS:
        df[c] = rng.integers(0, 10_000, n)
    for c in SENSITIVE_COLS:
        df[c] = rng.integers(1, 3, n)
    df[TARGET] = rng.integers(0, 2, n)
    return df


def test_features_do_not_depend_on_target_or_sensitive_attributes():
    df = _toy_accounts()
    a = features.engineer(df)
    shuffled = df.copy()
    shuffled[TARGET] = shuffled[TARGET].sample(frac=1, random_state=1).to_numpy()
    for c in SENSITIVE_COLS:
        shuffled[c] = 99
    pd.testing.assert_frame_equal(a, features.engineer(shuffled))
    assert not set(a.columns) & {TARGET, *SENSITIVE_COLS}


def test_features_are_row_local():
    """Engineering one row alone equals that row from the full frame -> no cross-sample statistics."""
    df = _toy_accounts()
    full = features.engineer(df)
    single = features.engineer(df.iloc[[17]])
    pd.testing.assert_frame_equal(full.iloc[[17]], single)


def test_woe_matches_hand_calculation():
    bins = pd.Series(["a"] * 100 + ["b"] * 100)
    y = pd.Series([0] * 90 + [1] * 10 + [0] * 60 + [1] * 40)
    t = woe.woe_iv_table(bins, y, smoothing=0.0)
    # bin a: goods 90/150, bads 10/50 -> ln(0.6/0.2)
    assert t.loc["a", "woe"] == pytest.approx(np.log(0.6 / 0.2))
    assert t.loc["b", "woe"] == pytest.approx(np.log(0.4 / 0.8))
    iv = (0.6 - 0.2) * np.log(3) + (0.4 - 0.8) * np.log(0.5)
    assert t["iv"].sum() == pytest.approx(iv)


def test_binner_is_monotone_and_handles_unseen_values():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.uniform(0, 1, 5000), name="x")
    y = pd.Series((rng.uniform(0, 1, 5000) < 0.05 + 0.4 * x).astype(int))
    b = woe.WoEBinner().fit(x.to_frame(), y)
    rates = b.tables_["x"]["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) > 0)
    new = pd.DataFrame({"x": [np.nan, -5.0, 10.0]})
    assert np.isfinite(b.transform(new)["x"]).all()


def test_ks_and_confusion():
    y = np.array([0, 0, 0, 1, 1])
    assert metrics.ks_statistic(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == pytest.approx(1.0)
    cm = metrics.confusion_at(y, [0.1, 0.6, 0.3, 0.8, 0.2], threshold=0.5)
    assert (cm["tn_approved_good"], cm["fp_declined_good"], cm["fn_approved_bad"], cm["tp_declined_bad"]) == (2, 1, 1, 1)


def test_expected_loss_and_break_even():
    a = business.Assumptions(lgd=0.75, ccf=0.5, margin=0.10)
    ead = business.exposure_at_default([100_000], [40_000], a.ccf)
    assert ead[0] == pytest.approx(40_000 + 0.5 * 60_000)
    assert business.expected_loss([0.1], a.lgd, ead)[0] == pytest.approx(0.1 * 0.75 * 70_000)
    p = a.break_even_pd()
    assert (1 - p) * a.margin - p * a.lgd == pytest.approx(0.0)
    # negative balances count as zero drawn
    assert business.exposure_at_default([10_000], [-500], 0.5)[0] == pytest.approx(5_000)


def test_profit_curve_endpoints():
    a = business.Assumptions()
    y = np.array([0, 1, 0, 1]); ead = np.full(4, 1000.0)
    c = business.profit_curve([0.05, 0.9, 0.2, 0.6], y, ead, a, grid=[0.0, 1.0])
    assert c.iloc[0]["realised_profit"] == 0
    assert c.iloc[1]["realised_profit"] == pytest.approx(2 * 100 - 2 * 750)
