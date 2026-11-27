"""Sector-neutral (and optionally beta-neutral) rank portfolio.

Sector neutrality: longs and shorts are picked WITHIN each sector (top/bottom
fraction per sector, equal weight, each sector nets to zero) — the portfolio
cannot express sector views by construction.

Beta neutrality: the short leg is rescaled so that the weighted beta of the
short leg matches the long leg (portfolio beta ~ 0), using the trailing
beta_63d carried through the predictions. This slightly breaks per-sector
dollar neutrality; realized portfolio beta is reported as a diagnostic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestResult


def run_neutral_backtest(
    predictions: pd.DataFrame,
    sectors: pd.Series,
    horizon: int,
    quantile: float = 0.2,
    cost_bps: float = 10.0,
    beta_neutral: bool = False,
) -> BacktestResult:
    dates = predictions.index.get_level_values(0).unique().sort_values()
    rebalance_dates = dates[::horizon]

    period_returns, turnovers, betas = [], [], []
    prev_weights = pd.Series(dtype=float)
    for dt in rebalance_dates:
        day = predictions.loc[dt].copy()
        day["sector"] = sectors.reindex(day.index)
        day = day.dropna(subset=["sector"])

        weights = pd.Series(0.0, index=day.index)
        for _, grp in day.groupby("sector"):
            if len(grp) < 5:
                continue
            n = max(int(len(grp) * quantile), 1)
            ranked = grp["pred"].sort_values()
            weights[ranked.index[-n:]] += 0.5 / n   # long leg, 0.5 gross per side per sector-share
            weights[ranked.index[:n]] -= 0.5 / n

        # normalize gross exposure to 2.0 (1.0 long / 1.0 short)
        gross_now = weights.abs().sum()
        if gross_now == 0:
            continue
        weights *= 2.0 / gross_now

        if beta_neutral and "beta_63d" in day.columns:
            beta = day["beta_63d"].clip(-1, 3)
            long_beta = (weights[weights > 0] * beta[weights > 0]).sum()
            short_beta = -(weights[weights < 0] * beta[weights < 0]).sum()
            if short_beta > 0.1:
                weights[weights < 0] *= long_beta / short_beta

        port_beta = float((weights * day.get("beta_63d", pd.Series(1.0, index=day.index))).sum())
        turnover = weights.sub(prev_weights, fill_value=0).abs().sum()
        gross = (weights * day["target_abs"]).sum()
        period_returns.append(gross - turnover * cost_bps / 10_000)
        turnovers.append(turnover)
        betas.append(port_beta)
        prev_weights = weights

    rets = pd.Series(period_returns, index=rebalance_dates[: len(period_returns)])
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
        "avg_portfolio_beta": float(np.mean(betas)),
        "n_periods": len(rets),
    }
    return BacktestResult(equity=equity, returns=rets, metrics=metrics)
