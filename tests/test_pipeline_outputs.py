"""Integrity checks on the real-data pipeline. Skipped if the dataset has not been downloaded."""
import json

import pytest

from credit_risk import data

ROOT = data.ROOT
pytestmark = pytest.mark.skipif(not data.RAW_XLS.exists(), reason="run scripts/download_data.py first")


def test_split_is_disjoint_stratified_and_complete():
    train, val, test = data.load()
    idx = [set(d.index) for d in (train, val, test)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert sum(len(i) for i in idx) == 30_000
    rates = [d[data.TARGET].mean() for d in (train, val, test)]
    assert max(rates) - min(rates) < 0.002


def test_reported_results_are_consistent():
    path = ROOT / "results" / "summary.json"
    if not path.exists():
        pytest.skip("run main.py first")
    s = json.loads(path.read_text())
    test_rows = {r["model"]: r for r in s["performance"] if r["split"] == "test"}
    for r in test_rows.values():
        assert 0.5 < r["auc"] < 1
        assert r["gini"] == pytest.approx(2 * r["auc"] - 1)
    cm = s["confusion_business"]
    assert sum(cm[k] for k in ["tn_approved_good", "fp_declined_good", "fn_approved_bad", "tp_declined_bad"]) == 6_000
    assert s["data"]["rows"] == 30_000 and s["data"]["defaults"] == 6_636
