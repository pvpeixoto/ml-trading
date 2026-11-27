"""GICS sector map for the current S&P 500 (from the Wikipedia constituents
table). Note: sectors of long-departed members are unknown; rows without a
sector fall back to the market when sector-neutralizing."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

from .membership import WIKI_URL, _norm

CACHE = Path(__file__).resolve().parent.parent / "cache" / "sp500_sectors.parquet"


def fetch_sectors(refresh: bool = False) -> pd.Series:
    """ticker -> GICS Sector."""
    if CACHE.exists() and not refresh:
        return pd.read_parquet(CACHE)["sector"]
    html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    current = pd.read_html(io.StringIO(html))[0]
    s = pd.Series(
        current["GICS Sector"].values,
        index=[_norm(x) for x in current["Symbol"]],
        name="sector",
    )
    s.to_frame().to_parquet(CACHE)
    return s
