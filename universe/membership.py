"""Point-in-time S&P 500 membership, reconstructed from Wikipedia.

The Wikipedia page carries two tables: current constituents and dated
"Selected changes" (additions/removals) going back decades. Replaying the
changes backwards from today's membership yields, for each ticker, the
intervals during which it was actually in the index.

Honest limitations:
- "Selected" changes: pre-2000s coverage is incomplete (fine for 2010+).
- Removed tickers that were delisted may have no yfinance data; they drop out
  of the price panel. The membership mask still prevents the worse error of
  treating late joiners (e.g. ABNB) as investable before they entered.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CACHE = Path(__file__).resolve().parent.parent / "cache" / "sp500_membership.parquet"


def _norm(sym: str) -> str:
    return str(sym).strip().upper().replace(".", "-")


def fetch_membership(refresh: bool = False) -> pd.DataFrame:
    """Return long-format membership: columns [ticker, start, end].

    `end` is NaT for current members. A ticker can have multiple rows if it
    left and re-entered the index.
    """
    if CACHE.exists() and not refresh:
        return pd.read_parquet(CACHE)

    html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    tables = pd.read_html(io.StringIO(html))
    current = tables[0]
    changes = tables[1]

    # Flatten the MultiIndex header of the changes table
    changes.columns = ["_".join(map(str, c)).lower() for c in changes.columns]
    date_col = next(c for c in changes.columns if "date" in c)
    add_col = next(c for c in changes.columns if "added" in c and "ticker" in c)
    rem_col = next(c for c in changes.columns if "removed" in c and "ticker" in c)

    changes = changes[[date_col, add_col, rem_col]].copy()
    changes.columns = ["date", "added", "removed"]
    changes["date"] = pd.to_datetime(changes["date"], format="%B %d, %Y", errors="coerce")
    changes = changes.dropna(subset=["date"]).sort_values("date", ascending=False)

    # State: members today; replay changes backwards in time.
    intervals: list[dict] = []
    open_since: dict[str, pd.Timestamp] = {}  # member -> earliest known-in date (None = unknown)
    members = {_norm(s) for s in current["Symbol"]}

    horizon_start = pd.Timestamp("1996-01-01")

    for _, row in changes.iterrows():
        dt = row["date"]
        added = _norm(row["added"]) if pd.notna(row["added"]) else None
        removed = _norm(row["removed"]) if pd.notna(row["removed"]) else None

        if added and added in members:
            # Going backwards: before `dt` this ticker was NOT in the index.
            intervals.append({"ticker": added, "start": dt, "end": open_since.pop(added, pd.NaT)})
            members.discard(added)
        if removed and removed not in members:
            # Going backwards: before `dt` this ticker WAS in the index.
            members.add(removed)
            open_since[removed] = dt

    # Whatever is still "member" going back past the last recorded change
    for m in members:
        intervals.append({"ticker": m, "start": horizon_start, "end": open_since.get(m, pd.NaT)})

    df = pd.DataFrame(intervals)
    df["end"] = pd.to_datetime(df["end"])
    df = df.sort_values(["ticker", "start"]).reset_index(drop=True)
    CACHE.parent.mkdir(exist_ok=True)
    df.to_parquet(CACHE)
    return df


def membership_mask(dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean DataFrame (index=date, columns=ticker): was ticker in the index?"""
    memb = fetch_membership()
    mask = pd.DataFrame(False, index=dates, columns=tickers)
    for _, row in memb[memb["ticker"].isin(tickers)].iterrows():
        end = row["end"] if pd.notna(row["end"]) else dates[-1]
        mask.loc[(dates >= row["start"]) & (dates <= end), row["ticker"]] = True
    return mask
