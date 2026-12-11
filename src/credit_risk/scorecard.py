"""Logistic-regression scorecard on WoE-transformed features (the classic bank baseline)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .woe import WoEBinner


@dataclass
class Scorecard:
    iv_min: float = 0.02
    corr_max: float = 0.70
    C: float = 1.0
    pdo: float = 20.0          # points to double the odds
    base_score: float = 600.0  # score at base odds
    base_odds: float = 50.0    # good:bad odds at base score
    non_monotone: set = field(default_factory=set)
    selected_: list = field(default_factory=list)
    dropped_: dict = field(default_factory=dict)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        self.binner_ = WoEBinner(non_monotone=self.non_monotone).fit(X, y)
        iv = self.binner_.iv()
        W = self.binner_.transform(X)
        candidates = [f for f in iv.index if iv[f] >= self.iv_min]
        for f in iv.index:
            if iv[f] < self.iv_min:
                self.dropped_[f] = f"IV {iv[f]:.4f} < {self.iv_min}"
        selected: list[str] = []
        for f in candidates:  # greedy by descending IV, skip near-duplicates
            clash = [s for s in selected if abs(np.corrcoef(W[f], W[s])[0, 1]) > self.corr_max]
            if clash:
                self.dropped_[f] = f"|corr| > {self.corr_max} with {clash[0]}"
            else:
                selected.append(f)
        # WoE is "log odds of good", so every coefficient predicting default should be negative.
        while True:
            lr = LogisticRegression(C=self.C, max_iter=2000).fit(W[selected], y)
            wrong = [f for f, c in zip(selected, lr.coef_[0]) if c > 0]
            if not wrong:
                break
            self.dropped_[wrong[0]] = "wrong-sign coefficient (multicollinearity)"
            selected.remove(wrong[0])
        self.selected_, self.model_ = selected, lr
        self.iv_ = iv
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        W = self.binner_.transform(X)[self.selected_]
        return self.model_.predict_proba(W)[:, 1]

    # ---- points scaling ---------------------------------------------------
    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Credit score: higher = safer. score = offset + factor * ln(good/bad odds)."""
        p = self.predict_proba(X)
        return self.offset + self.factor * np.log((1 - p) / p)

    def points_table(self) -> pd.DataFrame:
        rows = []
        n = len(self.selected_)
        b0 = self.model_.intercept_[0]
        for f, b in zip(self.selected_, self.model_.coef_[0]):
            t = self.binner_.describe_bins(f)
            for label, r in t.iterrows():
                # log-odds of *good* = -(b0 + b*woe); spread intercept evenly over features
                pts = self.factor * (-(b * r["woe"]) - b0 / n) + self.offset / n
                rows.append({"feature": f, "bin": label, "n_train": int(r["n"]),
                             "bad_rate": r["bad_rate"], "woe": r["woe"], "coef": b, "points": round(pts)})
        return pd.DataFrame(rows)
