"""Weight-of-Evidence binning and Information Value, fitted on training data only.

WoE_bin = ln( share of goods in bin / share of bads in bin )   (good = no default)
IV      = sum_bins (share_goods - share_bads) * WoE_bin
Positive WoE means lower-than-average risk. A small additive smoothing term keeps empty cells finite.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "MISSING"


def woe_iv_table(bin_labels: pd.Series, y: pd.Series, smoothing: float = 0.5) -> pd.DataFrame:
    tab = pd.crosstab(bin_labels, y).reindex(columns=[0, 1], fill_value=0)
    tab.columns = ["good", "bad"]
    goods = tab["good"] + smoothing
    bads = tab["bad"] + smoothing
    dist_good = goods / goods.sum()
    dist_bad = bads / bads.sum()
    tab["n"] = tab["good"] + tab["bad"]
    tab["bad_rate"] = tab["bad"] / tab["n"].where(tab["n"] > 0)
    tab["woe"] = np.log(dist_good / dist_bad)
    tab["iv"] = (dist_good - dist_bad) * tab["woe"]
    return tab


def _monotone_merge(edges: list[float], x: np.ndarray, y: np.ndarray, direction: int) -> list[float]:
    """Merge adjacent bins until bad rates are monotone in `direction` (+1 increasing, -1 decreasing)."""
    edges = list(edges)
    while len(edges) > 2:
        idx = np.digitize(x, edges[1:-1], right=True)
        rates = np.array([y[idx == k].mean() if (idx == k).any() else np.nan for k in range(len(edges) - 1)])
        diffs = np.diff(rates) * direction
        bad = np.where(~(diffs > 0))[0]
        if len(bad) == 0:
            break
        # remove the interior edge between the violating pair
        edges.pop(bad[0] + 1)
    return edges


@dataclass
class WoEBinner:
    max_bins: int = 8
    max_discrete_values: int = 12
    min_bin_share: float = 0.05
    non_monotone: set = field(default_factory=set)
    bins_: dict = field(default_factory=dict)
    tables_: dict = field(default_factory=dict)

    def _edges(self, name: str, x: pd.Series, y: pd.Series) -> list[float]:
        xs = x.dropna().to_numpy(dtype=float)
        uniq = np.unique(xs)
        if len(uniq) <= self.max_discrete_values:
            # discrete feature: one bin per value, then pool rare values into neighbours
            cuts = list((uniq[:-1] + uniq[1:]) / 2)
        else:
            qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
            cuts = list(np.unique(np.quantile(xs, qs)))
        edges = [-np.inf] + cuts + [np.inf]
        # enforce minimum bin size by merging small bins into their neighbour
        changed = True
        while changed and len(edges) > 2:
            changed = False
            idx = np.digitize(xs, edges[1:-1], right=True)
            counts = np.bincount(idx, minlength=len(edges) - 1)
            small = np.where(counts < self.min_bin_share * len(xs))[0]
            if len(small):
                k = small[0]
                edges.pop(k if k == len(edges) - 2 else k + 1)
                changed = True
        if name not in self.non_monotone and len(edges) > 2:
            mask = ~x.isna()
            rho = pd.Series(xs).corr(pd.Series(y[mask].to_numpy()), method="spearman")
            edges = _monotone_merge(edges, xs, y[mask].to_numpy(), 1 if rho >= 0 else -1)
        return edges

    def _label(self, name: str, x: pd.Series) -> pd.Series:
        edges = self.bins_[name]
        idx = np.digitize(x.fillna(0).to_numpy(dtype=float), edges[1:-1], right=True)
        labels = pd.Series(idx, index=x.index).astype(object)
        labels[x.isna()] = MISSING
        return labels

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEBinner":
        for name in X.columns:
            self.bins_[name] = self._edges(name, X[name], y)
            self.tables_[name] = woe_iv_table(self._label(name, X[name]), y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for name in self.bins_:
            woe_map = self.tables_[name]["woe"]
            labels = self._label(name, X[name])
            # unseen bin (e.g. MISSING not present in train) -> neutral WoE 0
            out[name] = labels.map(woe_map).astype(float).fillna(0.0)
        return out

    def iv(self) -> pd.Series:
        return pd.Series({k: t["iv"].sum() for k, t in self.tables_.items()}).sort_values(ascending=False)

    def describe_bins(self, name: str) -> pd.DataFrame:
        edges = self.bins_[name]
        t = self.tables_[name].copy()
        names = {}
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            names[k] = f"({lo:,.3g}, {hi:,.3g}]"
        t.index = [names.get(i, i) for i in t.index]
        return t
