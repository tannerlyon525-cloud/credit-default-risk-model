"""Expected loss (PD x LGD x EAD) and approval-cutoff profit curves.

Framing: each account is an approve/decline (or retain/cut-line) decision. Over the decision horizon
  * an approved account that does NOT default earns a net margin  = margin  x EAD
  * an approved account that DOES default loses                    = LGD     x EAD
  * a declined account earns and loses nothing (opportunity cost ignored).
Expected profit of approving = (1 - PD) * margin * EAD - PD * LGD * EAD,
so approving is profitable iff PD < margin / (margin + LGD)  (the break-even PD).
All monetary values are in New Taiwan dollars (NT$), as in the source data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Assumptions:
    lgd: float = 0.75     # unsecured card debt; recoveries are low (stated assumption, not estimated)
    ccf: float = 0.50     # credit conversion factor on the undrawn line
    margin: float = 0.10  # net revenue over the horizon as a share of EAD, after funding & servicing
    def break_even_pd(self) -> float:
        return self.margin / (self.margin + self.lgd)


def exposure_at_default(limit, current_balance, ccf: float) -> np.ndarray:
    """EAD = drawn balance + CCF x undrawn line. Negative (credit) balances count as zero drawn."""
    limit = np.asarray(limit, dtype=float)
    drawn = np.clip(np.asarray(current_balance, dtype=float), 0, None)
    undrawn = np.clip(limit - drawn, 0, None)
    return drawn + ccf * undrawn


def expected_loss(pd_, lgd, ead) -> np.ndarray:
    return np.asarray(pd_) * lgd * np.asarray(ead)


def profit_curve(pd_, y, ead, a: Assumptions, grid=None) -> pd.DataFrame:
    """For each PD cutoff, approve accounts with PD <= cutoff; report realised and expected profit."""
    pd_ = np.asarray(pd_); y = np.asarray(y); ead = np.asarray(ead)
    grid = np.round(np.arange(0.01, 1.0001, 0.005), 4) if grid is None else grid
    realised_unit = np.where(y == 1, -a.lgd * ead, a.margin * ead)
    expected_unit = (1 - pd_) * a.margin * ead - pd_ * a.lgd * ead
    rows = []
    for c in grid:
        appr = pd_ <= c
        rows.append({
            "cutoff_pd": float(c),
            "approval_rate": float(appr.mean()),
            "bad_rate_approved": float(y[appr].mean()) if appr.any() else np.nan,
            "realised_profit": float(realised_unit[appr].sum()),
            "expected_profit": float(expected_unit[appr].sum()),
            "expected_loss": float(expected_loss(pd_[appr], a.lgd, ead[appr]).sum()),
        })
    return pd.DataFrame(rows)


def best_cutoff(curve: pd.DataFrame, column: str = "realised_profit") -> float:
    return float(curve.loc[curve[column].idxmax(), "cutoff_pd"])


def evaluate_cutoff(pd_, y, ead, cutoff: float, a: Assumptions) -> dict:
    pd_ = np.asarray(pd_); y = np.asarray(y); ead = np.asarray(ead)
    appr = pd_ <= cutoff
    realised = np.where(y == 1, -a.lgd * ead, a.margin * ead)
    return {
        "cutoff_pd": float(cutoff),
        "approval_rate": float(appr.mean()),
        "bad_rate_approved": float(y[appr].mean()),
        "bad_rate_declined": float(y[~appr].mean()) if (~appr).any() else np.nan,
        "realised_profit": float(realised[appr].sum()),
        "approve_all_profit": float(realised.sum()),
        "loss_avoided": float(-realised[~appr & (y == 1)].sum()),
        "margin_forgone": float(realised[~appr & (y == 0)].sum()),
        "expected_loss_portfolio": float(expected_loss(pd_, a.lgd, ead).sum()),
        "realised_loss_portfolio": float((a.lgd * ead * y).sum()),
        "total_ead": float(ead.sum()),
    }


def bootstrap_profit_diff(y, ead, pd_a, cut_a, pd_b, cut_b, a: Assumptions, n_boot: int = 1000, seed: int = 0) -> dict:
    """Percentile bootstrap CI for realised profit(rule A) - profit(rule B) on the same accounts."""
    y = np.asarray(y); ead = np.asarray(ead)
    unit = np.where(y == 1, -a.lgd * ead, a.margin * ead)
    diff_unit = unit * (np.asarray(pd_a) <= cut_a) - unit * (np.asarray(pd_b) <= cut_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = [diff_unit[rng.integers(0, n, n)].sum() for _ in range(n_boot)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": float(diff_unit.sum()), "low": float(lo), "high": float(hi), "n_boot": n_boot}
