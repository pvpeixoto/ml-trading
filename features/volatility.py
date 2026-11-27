"""Volatility / risk family."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build(df: pd.DataFrame, market_close: pd.Series) -> pd.DataFrame:
    c = df["close"]
    ret = c.pct_change()
    mkt_ret = market_close.reindex(c.index).pct_change()
    out = pd.DataFrame(index=c.index)

    for w in (5, 21, 63, 252):
        out[f"vol_{w}d"] = ret.rolling(w).std() * np.sqrt(252)
    out["vol_regime"] = out["vol_21d"] / out["vol_252d"]

    out["max_dd_63d"] = c.rolling(63).apply(lambda x: (x / x.cummax() - 1).min(), raw=False)
    out["hl_range_5d"] = ((df["high"] - df["low"]) / c).rolling(5).mean()

    # Rolling beta vs the market (63d)
    cov = ret.rolling(63).cov(mkt_ret)
    var = mkt_ret.rolling(63).var()
    out["beta_63d"] = cov / var
    return out
