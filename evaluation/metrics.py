"""Signal-quality diagnostics.

- daily Rank IC series + stability report (mean, IR, t-stat, % positive, by year)
- decile analysis: mean forward excess return per prediction decile — a real
  signal should be roughly monotonic from D1 (worst) to D10 (best)
- yearly breakdown of portfolio returns
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_rank_ic(predictions: pd.DataFrame) -> pd.Series:
    def _ic(day: pd.DataFrame) -> float:
        if len(day) < 10:
            return np.nan
        return day["pred"].rank().corr(day["target"].rank())

    return predictions.groupby(level=0).apply(_ic).dropna()


def ic_report(ic: pd.Series) -> dict:
    n = len(ic)
    mean, std = ic.mean(), ic.std()
    return {
        "ic_mean": mean,
        "ic_std": std,
        "ic_ir": mean / std if std > 0 else np.nan,
        "ic_tstat": mean / (std / np.sqrt(n)) if std > 0 else np.nan,
        "pct_positive_days": (ic > 0).mean(),
        "n_days": n,
    }


def ic_by_year(ic: pd.Series) -> pd.Series:
    return ic.groupby(ic.index.year).mean()


def decile_analysis(predictions: pd.DataFrame) -> pd.Series:
    """Mean (excess) target per prediction decile, D1=worst..D10=best,
    deciles formed within each date (cross-sectional)."""
    df = predictions.copy()
    df["decile"] = (
        df.groupby(level=0)["pred"]
        .transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
        + 1
    )
    return df.groupby("decile")["target"].mean()


def monotonicity(deciles: pd.Series) -> float:
    """Spearman correlation between decile number and decile mean return
    (1.0 = perfectly monotonic ranking structure)."""
    return deciles.rank().corr(pd.Series(range(1, len(deciles) + 1), index=deciles.index).rank())


def returns_by_year(rets: pd.Series, periods_per_year: float) -> pd.DataFrame:
    grp = rets.groupby(rets.index.year)
    out = pd.DataFrame({
        "return": grp.apply(lambda r: (1 + r).prod() - 1),
        "sharpe": grp.apply(
            lambda r: r.mean() / r.std() * np.sqrt(periods_per_year) if r.std() > 0 else np.nan
        ),
        "hit_rate": grp.apply(lambda r: (r > 0).mean()),
    })
    return out
