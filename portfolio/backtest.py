"""Rank portfolio backtest with position/turnover realism.

PnL uses `target_abs` (real forward returns); the signal is `pred` (predicted
excess return). Long-short and long-only variants, costs charged on turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    metrics: dict


def run_backtest(
    predictions: pd.DataFrame,
    horizon: int,
    quantile: float = 0.1,
    cost_bps: float = 10.0,
    long_only: bool = False,
) -> BacktestResult:
    dates = predictions.index.get_level_values(0).unique().sort_values()
    rebalance_dates = dates[::horizon]

    period_returns, turnovers = [], []
    prev_weights = pd.Series(dtype=float)
    for dt in rebalance_dates:
        day = predictions.loc[dt]
        n = max(int(len(day) * quantile), 5)
        ranked = day["pred"].sort_values()
        weights = pd.Series(0.0, index=day.index)
        weights[ranked.index[-n:]] = 1.0 / n
        if not long_only:
            weights[ranked.index[:n]] = -1.0 / n

        turnover = weights.sub(prev_weights, fill_value=0).abs().sum()
        gross = (weights * day["target_abs"]).sum()
        period_returns.append(gross - turnover * cost_bps / 10_000)
        turnovers.append(turnover)
        prev_weights = weights

    rets = pd.Series(period_returns, index=rebalance_dates)
    equity = (1 + rets).cumprod()

    ppy = 252 / horizon
    ann_ret = equity.iloc[-1] ** (ppy / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(ppy)
    metrics = {
        "annual_return": ann_ret,
        "annual_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
        "hit_rate": (rets > 0).mean(),
        "avg_turnover": float(np.mean(turnovers)),
        "n_periods": len(rets),
    }
    return BacktestResult(equity=equity, returns=rets, metrics=metrics)
