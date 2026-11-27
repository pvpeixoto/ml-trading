"""Momentum family — absolute and market-relative, reversal-purged."""

from __future__ import annotations

import pandas as pd


def build(df: pd.DataFrame, market_close: pd.Series) -> pd.DataFrame:
    c = df["close"]
    mkt = market_close.reindex(c.index)
    out = pd.DataFrame(index=c.index)

    for w in (21, 63, 126, 252):
        out[f"mom_{w}d"] = c.pct_change(w)
        out[f"rel_mom_{w}d"] = c.pct_change(w) - mkt.pct_change(w)

    # Classic 12-1: 12 months excluding the most recent month
    out["mom_12m_ex_1m"] = c.shift(21).pct_change(231)
    out["rel_mom_12m_ex_1m"] = out["mom_12m_ex_1m"] - mkt.shift(21).pct_change(231)
    return out
