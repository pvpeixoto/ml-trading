"""Short-term reversal family — raw and market-abnormal returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build(df: pd.DataFrame, market_close: pd.Series) -> pd.DataFrame:
    c = df["close"]
    mkt = market_close.reindex(c.index)
    out = pd.DataFrame(index=c.index)

    for w in (1, 3, 5):
        out[f"ret_{w}d"] = c.pct_change(w)
        out[f"abn_ret_{w}d"] = c.pct_change(w) - mkt.pct_change(w)

    out["rsi_14"] = _rsi(c)
    for w in (20, 50, 200):
        out[f"dist_sma_{w}"] = c / c.rolling(w).mean() - 1
    return out
