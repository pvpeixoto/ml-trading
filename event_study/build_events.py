"""Experiment 008 — event table construction.

One row per (ticker, filing event): a new TTM observation of the fundamental
concepts, timestamped by its availability date (max filed of the pieces).

Features per event:
  GROUP A — fundamental change:
    d_rev_growth      : TTM revenue YoY now minus previous quarter's YoY
    d_op_margin       : TTM operating margin, QoQ change
    d_fcf_margin      : TTM FCF margin, QoQ change
    ni_growth         : TTM net income YoY
  GROUP B — historical-surprise proxies (vs own trajectory, NOT consensus):
    surprise_rev      : rev YoY minus median of previous 8 YoY observations
    surprise_ni       : NI YoY minus median of previous 8
  PRICE REACTION:
    pre_car_21        : sector-abnormal return [-21, -1] before the event
    pre_car_5         : sector-abnormal return [-5, -1]

Outcomes: CAR[+1,+w] for w in {1,3,5,10,21} (sector-abnormal, buy-and-hold),
starting the day AFTER the availability date (filings can land after close).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fundamentals.snapshot import _dedupe, _quarterly_series, _ttm_events
from ingestion.sec_facts import CACHE_DIR as FACTS_DIR

CAR_WINDOWS = [1, 3, 5, 10, 21]


def _ttm_table(facts: pd.DataFrame, concept: str) -> pd.DataFrame:
    fx = facts[facts["concept"] == concept]
    qs = _quarterly_series(fx)
    if len(qs) < 4:
        return pd.DataFrame(columns=["end", "available", "val"])
    rows = []
    for i in range(3, len(qs)):
        w = qs.iloc[i - 3 : i + 1]
        if (w["end"].iloc[-1] - w["end"].iloc[0]).days > 400:
            continue
        rows.append({
            "end": w["end"].iloc[-1],
            "available": w["available"].max(),
            "val": w["val"].sum(),
        })
    if not rows:
        return pd.DataFrame(columns=["end", "available", "val"])
    return pd.DataFrame(rows)


def build_ticker_events(ticker: str, abn: pd.Series) -> pd.DataFrame:
    fp = FACTS_DIR / f"{ticker}.parquet"
    if not fp.exists():
        return pd.DataFrame()
    facts = _dedupe(pd.read_parquet(fp))

    rev = _ttm_table(facts, "revenue").rename(columns={"val": "rev"})
    ni = _ttm_table(facts, "net_income").rename(columns={"val": "ni"})
    oi = _ttm_table(facts, "operating_income").rename(columns={"val": "oi"})
    ocf = _ttm_table(facts, "ocf").rename(columns={"val": "ocf"})
    cap = _ttm_table(facts, "capex").rename(columns={"val": "capex"})
    if len(rev) < 9:
        return pd.DataFrame()

    df = rev
    for other in (ni, oi, ocf, cap):
        if len(other):
            df = df.merge(other.drop(columns="available"), on="end", how="left")
        else:
            df[other.columns[-1]] = np.nan

    df = df.sort_values("end").reset_index(drop=True)
    df["rev_yoy"] = df["rev"] / df["rev"].shift(4) - 1
    df["ni_yoy"] = df["ni"] / df["ni"].shift(4).abs() - 1
    df["op_margin"] = df["oi"] / df["rev"]
    df["fcf_margin"] = (df["ocf"] - df["capex"]) / df["rev"]

    ev = pd.DataFrame({
        "event_date": df["available"],
        "d_rev_growth": df["rev_yoy"] - df["rev_yoy"].shift(1),
        "d_op_margin": df["op_margin"] - df["op_margin"].shift(1),
        "d_fcf_margin": df["fcf_margin"] - df["fcf_margin"].shift(1),
        "ni_growth": df["ni_yoy"],
        "surprise_rev": df["rev_yoy"]
        - df["rev_yoy"].shift(1).rolling(8, min_periods=4).median(),
        "surprise_ni": df["ni_yoy"]
        - df["ni_yoy"].shift(1).rolling(8, min_periods=4).median(),
    }).dropna(subset=["event_date"])
    ev["ticker"] = ticker

    # price reaction and CARs from the sector-abnormal return series
    if abn is None or abn.dropna().empty:
        return pd.DataFrame()
    idx = abn.index
    pos = idx.searchsorted(pd.DatetimeIndex(ev["event_date"]).as_unit("ns"))
    car_cols = {f"car_{w}": [] for w in CAR_WINDOWS}
    pre21, pre5 = [], []
    for p in pos:
        if p < 22 or p >= len(idx) - 22:
            pre21.append(np.nan); pre5.append(np.nan)
            for w in CAR_WINDOWS:
                car_cols[f"car_{w}"].append(np.nan)
            continue
        pre21.append(float((1 + abn.iloc[p - 21 : p]).prod() - 1))
        pre5.append(float((1 + abn.iloc[p - 5 : p]).prod() - 1))
        for w in CAR_WINDOWS:
            car_cols[f"car_{w}"].append(float((1 + abn.iloc[p + 1 : p + 1 + w]).prod() - 1))
    ev["pre_car_21"] = pre21
    ev["pre_car_5"] = pre5
    for w in CAR_WINDOWS:
        ev[f"car_{w}"] = car_cols[f"car_{w}"]
    return ev.dropna(subset=["car_21"])
