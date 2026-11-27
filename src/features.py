"""Feature engineering: cross-sectional features per symbol/date.

All features use only information available at the close of day t.
The target is the forward H-day return (t+1 open would be more conservative;
close-to-close keeps the first version simple).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 5  # forward return horizon in trading days


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
    ret = c.pct_change()

    feat = pd.DataFrame(index=df.index)
    feat["symbol"] = symbol

    # Momentum at multiple horizons (skip the most recent week for 3m+ signals
    # to avoid short-term reversal contamination)
    feat["mom_5d"] = c.pct_change(5)
    feat["mom_21d"] = c.pct_change(21)
    feat["mom_63d"] = c.pct_change(63).shift(5)
    feat["mom_126d"] = c.pct_change(126).shift(5)

    # Volatility and downside risk
    feat["vol_21d"] = ret.rolling(21).std() * np.sqrt(252)
    feat["vol_63d"] = ret.rolling(63).std() * np.sqrt(252)
    feat["max_dd_63d"] = c.rolling(63).apply(lambda x: (x / x.cummax() - 1).min(), raw=False)

    # Mean reversion / technicals
    feat["rsi_14"] = _rsi(c)
    feat["dist_sma_50"] = c / c.rolling(50).mean() - 1
    feat["dist_sma_200"] = c / c.rolling(200).mean() - 1

    # Volume pressure
    feat["vol_zscore_21d"] = (v - v.rolling(21).mean()) / v.rolling(21).std()

    # Range/gap behaviour
    feat["hl_range_5d"] = ((df["high"] - df["low"]) / c).rolling(5).mean()

    # Target: forward H-day return
    feat["target"] = c.pct_change(HORIZON).shift(-HORIZON)
    return feat


def build_panel(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-symbol features into a (date, symbol) panel and add
    cross-sectional ranks so the model sees relative, not absolute, values."""
    panel = pd.concat(
        [build_features(df, sym) for sym, df in prices.items()]
    ).set_index("symbol", append=True)

    feature_cols = [c for c in panel.columns if c != "target"]
    # Cross-sectional rank (0..1) per date — robust to regime shifts
    ranked = panel.groupby(level=0)[feature_cols].rank(pct=True)
    ranked.columns = [f"{c}_rank" for c in feature_cols]
    panel = panel.join(ranked)

    return panel.dropna()
