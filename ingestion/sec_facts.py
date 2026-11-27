"""SEC XBRL company facts -> point-in-time raw facts layer.

Source: https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json (same endpoint
the OpenBB SEC provider uses). Every fact carries [start, end, val, accn, form,
filed] — `filed` is the information-availability date, the heart of PIT.

Policy decisions (documented, frozen):
- Only 10-K / 10-Q family forms are kept (incl. /A amendments).
- For duplicate (concept, start, end) we keep the EARLIEST filed value: the
  market's first look at the number. Amendments stay in the raw layer with
  their own filed dates but the feature layer uses first-filed values.
- Rate limit ~8 req/s with a declared User-Agent per SEC fair-access policy.
"""

from __future__ import annotations

import os

import gzip
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "sec_facts"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# A SEC exige um contato no User-Agent: defina SEC_USER_AGENT com o seu.
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "ml-trading research contact@example.com")}

# concept -> list of us-gaap tag fallbacks (first match wins per fact row)
CONCEPTS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "assets": ["Assets"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "ocf": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
}
DEI_CONCEPTS = {"shares": ["EntityCommonStockSharesOutstanding"]}

FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


def cik_map() -> dict[str, str]:
    cache = CACHE_DIR / "cik_map.json"
    if cache.exists():
        return json.loads(cache.read_text())
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=30)
    r.raise_for_status()
    out = {
        row["ticker"].upper().replace(".", "-"): str(row["cik_str"]).zfill(10)
        for row in r.json().values()
    }
    cache.write_text(json.dumps(out))
    return out


def _extract(taxonomy: dict, tag_map: dict[str, list[str]], concept_src: str) -> list[dict]:
    rows = []
    for concept, tags in tag_map.items():
        # collect from ALL fallback tags (tag usage changes over the years,
        # e.g. SalesRevenueNet pre-2018 -> RevenueFromContractWithCustomer);
        # tag_priority lets the PIT layer dedupe (start, end) collisions.
        for priority, tag in enumerate(tags):
            node = taxonomy.get(tag)
            if not node:
                continue
            units = node.get("units", {})
            series = units.get("USD") or units.get("shares") or []
            for f in series:
                if f.get("form") not in FORMS or "val" not in f or not f.get("filed"):
                    continue
                rows.append({
                    "concept": concept,
                    "tag": tag,
                    "tag_priority": priority,
                    "start": f.get("start"),
                    "end": f.get("end"),
                    "val": f["val"],
                    "form": f["form"],
                    "filed": f["filed"],
                    "accn": f.get("accn"),
                    "src": concept_src,
                })
    return rows


def fetch_facts(ticker: str, cik: str) -> pd.DataFrame | None:
    cache = CACHE_DIR / f"{ticker}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    r = requests.get(url, headers=UA, timeout=60)
    if r.status_code != 200:
        return None
    data = json.loads(gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content)
    facts = data.get("facts", {})
    rows = _extract(facts.get("us-gaap", {}), CONCEPTS, "us-gaap")
    rows += _extract(facts.get("dei", {}), DEI_CONCEPTS, "dei")
    if not rows:
        return None
    df = pd.DataFrame(rows)
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col])
    df["ticker"] = ticker
    df.to_parquet(cache)
    return df


def download_universe(tickers: list[str]) -> None:
    cmap = cik_map()
    todo = [t for t in tickers if not (CACHE_DIR / f"{t}.parquet").exists()]
    print(f"{len(todo)} tickers to download")
    for i, t in enumerate(todo):
        cik = cmap.get(t)
        if cik is None:
            print(f"  no CIK for {t}")
            continue
        try:
            fetch_facts(t, cik)
        except Exception as exc:
            print(f"  {t} failed: {exc}")
        time.sleep(0.13)  # ~8 req/s, SEC fair-access
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(todo)}")


if __name__ == "__main__":
    universe = (
        Path(__file__).resolve().parent.parent / "universe_sp500.txt"
    ).read_text().split()
    download_universe(universe)
