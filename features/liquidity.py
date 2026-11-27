"""Liquidity / microstructure family."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build(df: pd.DataFrame, market_close: pd.Series) -> pd.DataFrame:  # noqa: ARG001
    c, v = df["close"], df["volume"]
    ret = c.pct_change()
    dollar_vol = c * v
    out = pd.DataFrame(index=c.index)

    out["log_dollar_vol_21d"] = np.log(dollar_vol.rolling(21).mean())
    out["vol_zscore_21d"] = (v - v.rolling(21).mean()) / v.rolling(21).std()
    out["volume_shock"] = v / v.rolling(63).mean()

    # Amihud illiquidity: |return| per unit of dollar volume (21d mean, scaled)
    out["amihud_21d"] = (ret.abs() / dollar_vol).rolling(21).mean() * 1e9

    # Overnight gap behaviour
    gap = df["open"] / c.shift(1) - 1
    out["gap_vol_21d"] = gap.rolling(21).std()
    return out
