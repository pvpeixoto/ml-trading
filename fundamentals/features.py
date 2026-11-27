"""Fundamental feature families: LEVEL and CHANGE, then cross-sectional
normalization (market z-score and sector z-score per date).

Economic hypotheses:
- Value: cheap vs cash generation should earn a premium.
- Quality: high-return businesses persist longer than the market prices in.
- Growth/Change: the market underreacts to fundamental TRAJECTORY —
  ROIC improving may matter more than ROIC high (fundamental momentum).
- Health: leverage changes carry information about management's information.

The model consumes only the normalized (z) features; raw ratios are kept for
diagnostics. Deltas use a 252-trading-day lookback of the PIT as-of series,
i.e. "value known today vs value known a year ago" — both sides PIT-correct.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ingestion.sec_facts import CACHE_DIR as FACTS_DIR
from fundamentals.snapshot import build_snapshot

LOOKBACK = 252


def _ratios(s: pd.DataFrame, price_df: pd.DataFrame) -> pd.DataFrame:
    close = price_df["close"]
    # yfinance close is split-adjusted; SEC share counts are as-reported.
    # Multiply reported shares by the product of split ratios AFTER t to
    # express them in today's (adjusted) share units.
    ratio = price_df.get("split_ratio")
    if ratio is not None:
        ratio = pd.to_numeric(ratio, errors="coerce").fillna(0.0)
        ratio = ratio.where(ratio > 0, 1.0)
        cum = ratio.cumprod()
        future_split = float(cum.iloc[-1]) / cum
    else:
        future_split = 1.0
    mktcap = close * s["shares"] * future_split
    fcf = s["ocf"] - s["capex"]
    out = pd.DataFrame(index=s.index)

    # Value
    out["earnings_yield"] = s["net_income"] / mktcap
    out["fcf_yield"] = fcf / mktcap
    out["sales_to_price"] = s["revenue"] / mktcap
    out["book_to_market"] = s["equity"] / mktcap

    # Quality
    out["roe"] = s["net_income"] / s["equity"]
    out["roa"] = s["net_income"] / s["assets"]
    out["gross_margin"] = s["gross_profit"] / s["revenue"]
    out["operating_margin"] = s["operating_income"] / s["revenue"]
    out["fcf_margin"] = fcf / s["revenue"]

    # Growth
    out["revenue_growth"] = s["revenue"] / s["revenue"].shift(LOOKBACK) - 1

    # Health
    out["debt_to_equity"] = s["debt"] / s["equity"]
    out["net_debt_ratio"] = (s["debt"] - s["cash"]) / s["assets"]

    # Change (fundamental momentum)
    for col in ["roe", "gross_margin", "operating_margin", "fcf_margin",
                "revenue_growth", "net_debt_ratio", "earnings_yield"]:
        out[f"delta_{col}"] = out[col] - out[col].shift(LOOKBACK)

    return out.replace([np.inf, -np.inf], np.nan)


def load_fundamental_panel(
    prices: dict[str, pd.DataFrame], sectors: pd.Series
) -> pd.DataFrame:
    """(date, symbol) panel of normalized fundamental features."""
    frames = []
    for sym, df in prices.items():
        fp = FACTS_DIR / f"{sym}.parquet"
        if not fp.exists():
            continue
        facts = pd.read_parquet(fp)
        snap = build_snapshot(facts, df.index)
        r = _ratios(snap, df)
        r["symbol"] = sym
        frames.append(r)

    panel = pd.concat(frames).set_index("symbol", append=True)
    panel.index.names = ["date", "symbol"]
    raw_cols = list(panel.columns)

    sec = sectors.reindex(panel.index.get_level_values("symbol"))
    panel["_sector"] = sec.to_numpy()

    def _z(g: pd.DataFrame) -> pd.DataFrame:
        return ((g - g.mean()) / g.std()).clip(-3, 3)

    mz = panel.groupby(level="date")[raw_cols].transform(_z)
    mz.columns = [f"{c}_mz" for c in raw_cols]
    sz = panel.groupby([panel.index.get_level_values("date"), panel["_sector"]])[
        raw_cols
    ].transform(_z)
    sz.columns = [f"{c}_sz" for c in raw_cols]

    return pd.concat([panel[raw_cols], mz, sz], axis=1)
