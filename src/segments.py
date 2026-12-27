"""Four buckets: model risk × profit. Thresholds are quantiles, not magic constants."""

from __future__ import annotations

import pandas as pd

HIGH_RISK = "high risk"
LOW_RISK = "low risk"
HIGH_PROFIT = "high profit"
LOW_PROFIT = "low profit"


def assign_segment(
    probability: pd.Series,
    profit: pd.Series,
    q: float = 0.7,
) -> pd.Series:
    """q-quantile of each series. Independent cuts, then four labels."""
    if not probability.index.is_unique or not profit.index.is_unique:
        raise ValueError("Expected one row per customer")
    if not probability.index.equals(profit.index):
        if not probability.index.symmetric_difference(profit.index).empty:
            raise ValueError("Risk and profit must cover the same customers")
        profit = profit.reindex(probability.index)
    if probability.isna().any() or not probability.between(0, 1).all():
        raise ValueError("Expected probabilities between 0 and 1")
    if profit.isna().any() or profit.isin([float("inf"), float("-inf")]).any():
        raise ValueError("Expected finite profit values")
    p_cut = probability.quantile(q)
    m_cut = profit.quantile(q)
    risk = pd.Series(LOW_RISK, index=probability.index)
    risk = risk.mask(probability >= p_cut, HIGH_RISK)
    money = pd.Series(LOW_PROFIT, index=profit.index)
    money = money.mask(profit >= m_cut, HIGH_PROFIT)
    return risk + ", " + money
