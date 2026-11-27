"""Targets: forward returns at one horizon, in three flavours.

- target_abs            : raw forward return (backtest PnL; "is the model
                          predicting the market?")
- target_market_neutral : minus equal-weight market ("stock vs market")
- target_sector_neutral : minus equal-weight GICS sector ("stock vs peers")

The training label is chosen per experiment; all three are carried so
evaluation can ask which layer the model is actually predicting.
"""

from __future__ import annotations

import pandas as pd

HORIZONS = (1, 5, 21, 63)


def build_targets(
    close: pd.Series,
    market_close: pd.Series,
    sector_close: pd.Series | None,
    horizon: int,
) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index)
    fwd = close.pct_change(horizon).shift(-horizon)
    fwd_mkt = market_close.reindex(close.index).pct_change(horizon).shift(-horizon)

    out["target_abs"] = fwd
    out["target_market_neutral"] = fwd - fwd_mkt
    if sector_close is not None:
        fwd_sec = sector_close.reindex(close.index).pct_change(horizon).shift(-horizon)
        out["target_sector_neutral"] = fwd - fwd_sec
    else:
        out["target_sector_neutral"] = out["target_market_neutral"]
    return out
