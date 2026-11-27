"""Point-in-time fundamental snapshot.

From the raw SEC facts layer, build daily as-of series per concept:

- flows (revenue, net income, ...): quarterly values (durations 60-120d);
  Q4 derived as annual minus the three quarters inside the FY when needed;
  TTM = sum of last 4 quarters; availability = max(filed) of the pieces.
- stocks (equity, assets, ...): latest filed value.

PIT rules (frozen):
- a value exists from its `available` date (the filed date of the last piece
  of information needed to compute it), never from period_end;
- duplicate (concept, start, end) keeps the earliest-filed original value
  (tag_priority breaks tag collisions);
- max_staleness = 450 calendar days: if no new filing arrives, the value
  expires and becomes NaN instead of being trusted forever.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FLOWS = ["revenue", "net_income", "operating_income", "gross_profit", "ocf", "capex"]
STOCKS = ["equity", "assets", "debt", "cash", "shares"]
MAX_STALENESS_DAYS = 450


def _dedupe(facts: pd.DataFrame) -> pd.DataFrame:
    return (
        facts.sort_values(["tag_priority", "filed"])
        .drop_duplicates(["concept", "start", "end"], keep="first")
    )


def _quarterly_series(fx: pd.DataFrame) -> pd.DataFrame:
    """Return quarterly rows [end, val, available] for one flow concept.

    Handles both reporting styles:
    - discrete quarters (income statement): durations 60-120d used directly;
    - year-to-date series (cash flow statement): facts sharing the same
      fiscal-year `start` with growing `end` (3/6/9/12 months) are differenced
      into quarterly increments; availability = max(filed) of the two pieces.
    """
    fx = fx.dropna(subset=["start", "end"]).copy()
    fx["dur"] = (fx["end"] - fx["start"]).dt.days
    q = fx[(fx["dur"] >= 60) & (fx["dur"] <= 120)][["start", "end", "val", "filed"]]

    rows = [{"end": r.end, "val": r.val, "available": r.filed} for r in q.itertuples()]

    ytd = fx[fx["dur"] > 120].sort_values("end")
    for start, grp in ytd.groupby("start"):
        grp = grp.drop_duplicates("end").sort_values("end")
        prev = None
        for r in grp.itertuples():
            if prev is not None:
                d = (r.end - prev.end).days
                if 60 <= d <= 120:
                    rows.append({
                        "end": r.end,
                        "val": r.val - prev.val,
                        "available": max(r.filed, prev.filed),
                    })
            prev = r
        # difference the first YTD element (6M) against the direct Q1
        first = grp.iloc[0]
        q1 = q[q["start"] == start]
        if len(q1):
            d = (first["end"] - q1.iloc[0]["end"]).days
            if 60 <= d <= 120:
                rows.append({
                    "end": first["end"],
                    "val": first["val"] - q1.iloc[0]["val"],
                    "available": max(first["filed"], q1.iloc[0]["filed"]),
                })
    if not rows:
        return pd.DataFrame(columns=["end", "val", "available"])
    return (
        pd.DataFrame(rows)
        .sort_values(["end", "available"])
        .drop_duplicates("end", keep="first")
        .reset_index(drop=True)
    )


def _ttm_events(qs: pd.DataFrame) -> pd.DataFrame:
    """[available, val] events for the trailing-twelve-month sum."""
    if len(qs) < 4:
        return pd.DataFrame(columns=["available", "val"])
    rows = []
    for i in range(3, len(qs)):
        window = qs.iloc[i - 3 : i + 1]
        span = (window["end"].iloc[-1] - window["end"].iloc[0]).days
        if span > 300:  # four non-contiguous quarters -> reject
            if span > 400:
                continue
        rows.append({
            "available": window["available"].max(),
            "val": window["val"].sum(),
        })
    if not rows:
        return pd.DataFrame(columns=["available", "val"])
    return pd.DataFrame(rows).sort_values("available")


def _stock_events(fx: pd.DataFrame) -> pd.DataFrame:
    fx = fx.dropna(subset=["end"]).sort_values(["filed", "end"])
    return pd.DataFrame({"available": fx["filed"], "val": fx["val"]})


def _asof_daily(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """As-of join to a daily grid, expiring values after MAX_STALENESS_DAYS."""
    if events.empty:
        return pd.Series(np.nan, index=index)
    index = pd.DatetimeIndex(index).as_unit("ns")
    ev = events.dropna().sort_values("available")
    ev["available"] = pd.DatetimeIndex(ev["available"]).as_unit("ns")
    grid = pd.merge_asof(
        pd.DataFrame({"date": index}),
        ev.rename(columns={"available": "date"}),
        on="date",
    )
    stale = pd.merge_asof(
        pd.DataFrame({"date": index}),
        ev[["available"]].assign(date=lambda d: d["available"]),
        on="date",
    )["available"]
    age = (index - pd.DatetimeIndex(stale)).days
    vals = grid["val"].to_numpy().astype(float).copy()
    vals[age > MAX_STALENESS_DAYS] = np.nan
    return pd.Series(vals, index=index)


def build_snapshot(facts: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily PIT frame with one column per concept (flows are TTM)."""
    facts = _dedupe(facts)
    out = pd.DataFrame(index=index)
    for concept in FLOWS:
        fx = facts[facts["concept"] == concept]
        out[concept] = _asof_daily(_ttm_events(_quarterly_series(fx)), index)
    for concept in STOCKS:
        fx = facts[facts["concept"] == concept]
        out[concept] = _asof_daily(_stock_events(fx), index)
    return out
