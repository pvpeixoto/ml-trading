"""Experiment sweep with frozen methodology.

Frozen (never silently changed — a change means a NEW experiment file):
  universe  : S&P 500 point-in-time (Wikipedia membership v0.1)
  period    : 2015-01-01 .. 2026-07-17
  validation: purged walk-forward, train >= 504d, test 63d, embargo = horizon
  costs     : 10 bps per unit turnover
  portfolio : rank top/bottom 10%, equal weight

Sweep:
  001: horizon  5d, market-neutral label
  002: horizon 21d, market-neutral label
  003: horizon 63d, market-neutral label
  004: horizon 21d, sector-neutral label
"""

import json
import time
from datetime import date
from pathlib import Path

from evaluation.metrics import (
    daily_rank_ic, decile_analysis, ic_by_year, ic_report,
    monotonicity, returns_by_year,
)
from features import build_panel
from ingestion.openbb_loader import load_prices
from portfolio.backtest import run_backtest
from validation.walk_forward import run as walk_forward

MIN_OBS = 800
UNIVERSE = Path(__file__).with_name("universe_sp500.txt").read_text().split()
OUTDIR = Path(__file__).with_name("experiments")

SWEEP = [
    ("001_5d_mktneutral", 5, "target_market_neutral"),
    ("002_21d_mktneutral", 21, "target_market_neutral"),
    ("003_63d_mktneutral", 63, "target_market_neutral"),
    ("004_21d_sectorneutral", 21, "target_sector_neutral"),
]


def run_experiment(name: str, horizon: int, label: str, prices: dict) -> dict:
    t0 = time.time()
    print(f"\n=== {name} (horizon={horizon}d, label={label}) ===")
    panel = build_panel(prices, horizon=horizon, use_membership=True)
    avg_per_day = panel.groupby(level=0).size().mean()
    print(f"  panel {panel.shape[0]:,} rows, ~{avg_per_day:.0f} stocks/day")

    preds = walk_forward(panel, horizon=horizon, label=label)

    ic = daily_rank_ic(preds)
    rep = ic_report(ic)
    dec = decile_analysis(preds)
    mono = monotonicity(dec)

    bt = run_backtest(preds, horizon=horizon)
    yearly = returns_by_year(bt.returns, periods_per_year=252 / horizon)

    result = {
        "name": name,
        "horizon": horizon,
        "label": label,
        "n_obs": int(panel.shape[0]),
        "avg_stocks_per_day": round(float(avg_per_day), 1),
        **{k: round(float(v), 4) for k, v in rep.items()},
        "monotonicity": round(float(mono), 3),
        "deciles": {int(k): round(float(v), 5) for k, v in dec.items()},
        "ic_by_year": {int(k): round(float(v), 4) for k, v in ic_by_year(ic).items()},
        "backtest": {k: round(float(v), 4) for k, v in bt.metrics.items()},
        "yearly": {
            int(y): {k: round(float(v), 4) for k, v in row.items()}
            for y, row in yearly.iterrows()
        },
        "runtime_s": round(time.time() - t0, 1),
    }

    print(f"  IC {rep['ic_mean']:+.4f}  IR {rep['ic_ir']:+.3f}  t {rep['ic_tstat']:+.2f}"
          f"  mono {mono:+.2f}")
    print(f"  L/S sharpe {bt.metrics['sharpe']:+.2f}  ret {bt.metrics['annual_return']:+.2%}"
          f"  turnover {bt.metrics['avg_turnover']:.2f}  ({result['runtime_s']}s)")
    return result


def main() -> None:
    print(f"Loading {len(UNIVERSE)} symbols (cached)...")
    prices = load_prices(UNIVERSE, start=date(2015, 1, 1), end=date(2026, 7, 17))
    prices = {s: df for s, df in prices.items() if len(df) >= MIN_OBS}
    print(f"{len(prices)} symbols usable")

    results = [run_experiment(name, h, label, prices) for name, h, label in SWEEP]
    out = OUTDIR / "results_sweep_001_004.json"
    out.write_text(json.dumps(results, indent=2))

    print("\n\n===== COMPARISON =====")
    hdr = f"{'experiment':24s} {'IC':>8s} {'IC_IR':>7s} {'t':>6s} {'mono':>6s} {'sharpe':>7s} {'turn':>6s}"
    print(hdr)
    for r in results:
        print(f"{r['name']:24s} {r['ic_mean']:+8.4f} {r['ic_ir']:+7.3f} {r['ic_tstat']:+6.2f}"
              f" {r['monotonicity']:+6.2f} {r['backtest']['sharpe']:+7.2f}"
              f" {r['backtest']['avg_turnover']:6.2f}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
