"""Data layer: fetch OHLCV via the OpenBB yfinance provider (Fetcher pattern).

Uses the same TransformQuery -> ExtractData -> TransformData pipeline that the
OpenBB Platform router calls internally, without needing the full `openbb`
meta-package installed.
"""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pandas as pd
from openbb_yfinance.models.equity_historical import YFinanceEquityHistoricalFetcher

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _fetch_batch(symbols: list[str], start: date, end: date) -> pd.DataFrame:
    """One provider call for many symbols (comma-separated, supported by the
    yfinance provider). Returns rows with a `symbol` column."""
    params = {
        "symbol": ",".join(symbols),
        "start_date": start,
        "end_date": end,
        "interval": "1d",
    }
    result = asyncio.run(YFinanceEquityHistoricalFetcher.fetch_data(params, {}))
    df = pd.DataFrame([r.model_dump() for r in result])
    if df.empty:
        return df
    if "symbol" not in df.columns:  # single-symbol responses omit the column
        df["symbol"] = symbols[0]
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_prices(
    symbols: list[str], start: date, end: date, batch_size: int = 50
) -> dict[str, pd.DataFrame]:
    """Load daily OHLCV per symbol, batched, with a local parquet cache."""
    out: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for sym in symbols:
        cache = CACHE_DIR / f"{sym}_{start}_{end}.parquet"
        if cache.exists():
            out[sym] = pd.read_parquet(cache)
        else:
            missing.append(sym)

    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        try:
            df = _fetch_batch(batch, start, end)
        except Exception as exc:  # a bad ticker shouldn't kill the whole run
            print(f"  batch {batch[0]}..{batch[-1]} failed: {exc}")
            continue
        for sym, grp in df.groupby("symbol"):
            sub = grp.drop(columns="symbol").set_index("date").sort_index()
            sub.to_parquet(CACHE_DIR / f"{sym}_{start}_{end}.parquet")
            out[sym] = sub
        print(f"  fetched {min(i + batch_size, len(missing))}/{len(missing)} new symbols")
    return out
