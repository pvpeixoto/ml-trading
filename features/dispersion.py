"""Market-environment family: cross-sectional dispersion.

Same value for every stock on a given date — it tells the model *when*
cross-sectional signals have room to work (high dispersion = winners and
losers actually diverge). Economic rationale: relative-value strategies earn
more when the cross-section is wide; later this feeds the regime model.
"""

from __future__ import annotations

import pandas as pd


def market_dispersion(closes: pd.DataFrame) -> pd.DataFrame:
    rets = closes.pct_change()
    xdisp = rets.std(axis=1)  # cross-sectional std of daily returns
    out = pd.DataFrame(index=closes.index)
    out["mkt_dispersion_21d"] = xdisp.rolling(21).mean()
    out["mkt_dispersion_ratio"] = xdisp.rolling(21).mean() / xdisp.rolling(252).mean()
    out["mkt_vol_21d"] = rets.mean(axis=1).rolling(21).std() * (252 ** 0.5)
    return out
