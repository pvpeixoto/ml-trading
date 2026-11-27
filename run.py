"""Quant research pipeline:
ingestion (OpenBB) -> point-in-time universe -> feature families -> targets
-> purged walk-forward -> rank portfolio -> statistical evaluation.
"""

from datetime import date
from pathlib import Path

from evaluation.metrics import daily_rank_ic, ic_by_year, ic_report
from features import build_panel
from ingestion.openbb_loader import load_prices
from portfolio.backtest import run_backtest
from validation.walk_forward import run as walk_forward

HORIZON = 5
MIN_OBS = 800

UNIVERSE = Path(__file__).with_name("universe_sp500.txt").read_text().split()


def main() -> None:
    print(f"[1/5] Loading {len(UNIVERSE)} symbols via OpenBB yfinance provider...")
    prices = load_prices(UNIVERSE, start=date(2015, 1, 1), end=date(2026, 7, 17))
    prices = {s: df for s, df in prices.items() if len(df) >= MIN_OBS}
    print(f"      {len(prices)} symbols with >= {MIN_OBS} observations")

    print("[2/5] Building feature panel (point-in-time membership applied)...")
    panel = build_panel(prices, horizon=HORIZON, use_membership=True)
    n_dates = panel.index.get_level_values(0).nunique()
    print(f"      {panel.shape[0]:,} rows x {panel.shape[1]} cols over {n_dates} dates")

    print("[3/5] Purged walk-forward (excess-return target)...")
    preds = walk_forward(panel, horizon=HORIZON)

    print("[4/5] Signal diagnostics...")
    ic = daily_rank_ic(preds)
    rep = ic_report(ic)
    print(f"      Rank IC mean : {rep['ic_mean']:+.4f}")
    print(f"      IC IR        : {rep['ic_ir']:+.3f}   t-stat: {rep['ic_tstat']:+.2f}")
    print(f"      % dias IC>0  : {rep['pct_positive_days']:.1%}  ({rep['n_days']} dias)")
    print("      IC por ano:")
    for year, val in ic_by_year(ic).items():
        print(f"        {year}: {val:+.4f}")

    print("[5/5] Backtest (top/bottom 10%, 10 bps)...")
    for label, long_only in [("LONG-SHORT", False), ("LONG-ONLY", True)]:
        m = run_backtest(preds, horizon=HORIZON, long_only=long_only).metrics
        print(
            f"      {label:10s} ret {m['annual_return']:+.2%}  vol {m['annual_vol']:.2%}"
            f"  sharpe {m['sharpe']:+.2f}  maxDD {m['max_drawdown']:.1%}"
            f"  turnover {m['avg_turnover']:.2f}"
        )


if __name__ == "__main__":
    main()
