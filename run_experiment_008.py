"""Experiment 008 — Fundamental Event Alpha.

Hypothesis: the market takes days/weeks to incorporate newly FILED fundamental
information; post-filing sector-abnormal returns (CAR) are predictable from
the magnitude of the fundamental change / historical surprise, especially
when the price has NOT yet reacted (underreaction).

Method (no ML): quintile tables of each event feature vs CAR[+1,+w],
monotonicity, clustered t-stats (by event quarter), yearly consistency,
and the 2x2 interaction: fundamental improvement x pre-event price reaction.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_price_alpha import sector_abnormal_returns
from event_study.build_events import CAR_WINDOWS, build_ticker_events
from ingestion.openbb_loader import load_prices
from universe.membership import membership_mask
from universe.sectors import fetch_sectors

OUTDIR = Path(__file__).with_name("experiments")
UNIVERSE = Path(__file__).with_name("universe_sp500.txt").read_text().split()

FEATURES = ["d_rev_growth", "d_op_margin", "d_fcf_margin", "ni_growth",
            "surprise_rev", "surprise_ni"]


def clustered_tstat(df: pd.DataFrame, col: str) -> float:
    """t-stat of mean CAR clustering by calendar quarter (events within a
    quarter share market conditions)."""
    g = df.groupby(pd.PeriodIndex(df["event_date"], freq="Q"))[col].mean()
    return float(g.mean() / (g.std() / np.sqrt(len(g))))


def main() -> None:
    prices = load_prices(UNIVERSE, start=date(2015, 1, 1), end=date(2026, 7, 17))
    prices = {s: df for s, df in prices.items() if len(df) >= 800}
    sectors = fetch_sectors()
    abn = sector_abnormal_returns(prices, sectors)

    frames = []
    for sym in prices:
        ev = build_ticker_events(sym, abn.get(sym))
        if len(ev):
            frames.append(ev)
    events = pd.concat(frames, ignore_index=True)
    events["event_date"] = pd.DatetimeIndex(events["event_date"]).as_unit("ns")
    events = events[events["event_date"] >= "2016-01-01"]

    # PIT membership filter
    dates = pd.DatetimeIndex(sorted(events["event_date"].unique()))
    mask = membership_mask(dates, list(prices))
    keep = [
        bool(mask.at[r.event_date, r.ticker]) if r.ticker in mask.columns else False
        for r in events.itertuples()
    ]
    events = events[keep].reset_index(drop=True)

    # winsorize features at 1%/99%
    for c in FEATURES + ["pre_car_21", "pre_car_5"]:
        lo, hi = events[c].quantile([0.01, 0.99])
        events[c] = events[c].clip(lo, hi)

    print(f"{len(events):,} filing events after membership filter "
          f"({events['event_date'].min().date()} .. {events['event_date'].max().date()})")
    print(f"mean CAR[+1,+21] all events: {events['car_21'].mean():+.4%}")

    results = {"n_events": int(len(events))}

    # ---------- quintile tables ----------
    for feat in FEATURES:
        sub = events.dropna(subset=[feat])
        sub = sub.assign(q=pd.qcut(sub[feat].rank(method="first"), 5, labels=False) + 1)
        tab = sub.groupby("q")[[f"car_{w}" for w in CAR_WINDOWS]].mean()
        q5, q1 = sub[sub.q == 5], sub[sub.q == 1]
        diff = q5["car_21"].mean() - q1["car_21"].mean()
        # t-stat of the Q5-Q1 difference, clustered by quarter
        merged = pd.concat([q5.assign(sign=1), q1.assign(sign=-1)])
        merged["signed_car"] = merged["car_21"] * merged["sign"]
        t = clustered_tstat(merged, "signed_car")
        mono = tab["car_21"].rank().corr(pd.Series([1, 2, 3, 4, 5], index=tab.index))
        print(f"\n{feat:15s} Q5-Q1 CAR21 {diff:+.4%}  t(clust) {t:+.2f}  mono {mono:+.2f}")
        print("  " + tab.round(4).to_string().replace("\n", "\n  "))
        results[feat] = {
            "q5_q1_car21": float(diff),
            "tstat": float(t),
            "monotonicity": float(mono),
            "quintiles_car21": tab["car_21"].round(5).to_dict(),
        }

    # ---------- interaction: improvement x pre-event reaction ----------
    print("\n=== INTERACTION: surprise_rev x pre_car_21 (mean CAR[+1,+21]) ===")
    sub = events.dropna(subset=["surprise_rev", "pre_car_21"])
    sub = sub.assign(
        fund=np.where(sub["surprise_rev"] >= sub["surprise_rev"].median(), "improve", "worsen"),
        px=np.where(sub["pre_car_21"] >= sub["pre_car_21"].median(), "reacted", "not_reacted"),
    )
    cell = sub.groupby(["fund", "px"])["car_21"].agg(["mean", "count"])
    print(cell.round(4).to_string())
    results["interaction"] = {
        f"{f}_{p}": {"mean_car21": float(m), "n": int(n)}
        for (f, p), (m, n) in cell.iterrows()
    }
    tgt = sub[(sub.fund == "improve") & (sub.px == "not_reacted")]
    print(f"\n'improve + not_reacted' CAR21 {tgt['car_21'].mean():+.4%}"
          f"  t(clust) {clustered_tstat(tgt, 'car_21'):+.2f}  n {len(tgt)}")
    results["improve_not_reacted"] = {
        "mean_car21": float(tgt["car_21"].mean()),
        "tstat": float(clustered_tstat(tgt, "car_21")),
        "n": int(len(tgt)),
    }

    # yearly consistency of the headline cell
    yr = tgt.groupby(tgt["event_date"].dt.year)["car_21"].mean()
    print("by year: " + "  ".join(f"{y}:{v:+.3%}" for y, v in yr.items()))
    results["improve_not_reacted_by_year"] = {int(y): float(v) for y, v in yr.items()}

    events.to_parquet(OUTDIR / "events_008.parquet")
    (OUTDIR / "results_008.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved events + results to {OUTDIR}")


if __name__ == "__main__":
    main()
