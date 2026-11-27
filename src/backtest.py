"""Backtest: long-short portfolio from model predictions, with costs.

Each rebalance (every HORIZON days) goes long the top quantile of predicted
forward returns and short the bottom quantile, equal-weighted, charging
transaction costs on turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import HORIZON


@dataclass
class BacktestResult:
    equity: pd.Series
    metrics: dict


def run_backtest(
    predictions: pd.DataFrame,
    quantile: float = 0.2,
    cost_bps: float = 10.0,
    long_only: bool = False,
) -> BacktestResult:
    dates = predictions.index.get_level_values(0).unique().sort_values()
    rebalance_dates = dates[::HORIZON]

    period_returns, prev_weights = [], pd.Series(dtype=float)
    for dt in rebalance_dates:
        day = predictions.loc[dt]
        n = max(int(len(day) * quantile), 1)
        ranked = day["pred"].sort_values()
        longs, shorts = ranked.index[-n:], ranked.index[:n]

        weights = pd.Series(0.0, index=day.index)
        weights[longs] = 1.0 / n
        if not long_only:
            weights[shorts] = -1.0 / n

        turnover = weights.sub(prev_weights, fill_value=0).abs().sum()
        gross = (weights * day["target"]).sum()
        period_returns.append(gross - turnover * cost_bps / 10_000)
        prev_weights = weights

    rets = pd.Series(period_returns, index=rebalance_dates)
    equity = (1 + rets).cumprod()

    periods_per_year = 252 / HORIZON
    ann_ret = equity.iloc[-1] ** (periods_per_year / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(periods_per_year)
    metrics = {
        "annual_return": ann_ret,
        "annual_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
        "hit_rate": (rets > 0).mean(),
        "n_periods": len(rets),
    }
    return BacktestResult(equity=equity, metrics=metrics)
