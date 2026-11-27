"""Experiment 005 — Pure Stock Selection + inference battery.

Frozen methodology (same as sweep 001-004): S&P 500 PIT, 2015-2026,
purged walk-forward, 10 bps costs.

Runs two configs at horizon 63d, persisting raw OOS predictions to parquet:
  003b: label = target_market_neutral  (re-run of frozen 003, now saving preds)
  005 : label = target_residual        (market beta + sector factor removed)

For each: full inference battery (iid vs Newey-West vs non-overlapping vs
block bootstrap) and portfolio decomposition:
  A market-neutral rank portfolio (as before)
  B sector-neutral portfolio
  C sector-neutral + beta-neutral portfolio
"""

import json
import time
from datetime import date
from pathlib import Path

from evaluation.inference import full_report
from evaluation.metrics import daily_rank_ic, decile_analysis, ic_by_year, monotonicity
from features import build_panel
from ingestion.openbb_loader import load_prices
from portfolio.backtest import run_backtest
from portfolio.neutral import run_neutral_backtest
from universe.sectors import fetch_sectors
from validation.walk_forward import run as walk_forward

HORIZON = 63
MIN_OBS = 800
UNIVERSE = Path(__file__).with_name("universe_sp500.txt").read_text().split()
OUTDIR = Path(__file__).with_name("experiments")

CONFIGS = [
    ("003b_63d_mktneutral", "target_market_neutral"),
    ("005_63d_residual", "target_residual"),
]


def main() -> None:
    t0 = time.time()
    prices = load_prices(UNIVERSE, start=date(2015, 1, 1), end=date(2026, 7, 17))
    prices = {s: df for s, df in prices.items() if len(df) >= MIN_OBS}
    sectors = fetch_sectors()
    print(f"{len(prices)} symbols usable")

    panel = build_panel(prices, horizon=HORIZON, use_membership=True)
    print(f"panel {panel.shape[0]:,} rows x {panel.shape[1]} cols  ({time.time()-t0:.0f}s)")

    results = {}
    for name, label in CONFIGS:
        t1 = time.time()
        print(f"\n=== {name} (label={label}) ===")
        preds = walk_forward(panel, horizon=HORIZON, label=label, carry_cols=("beta_63d",))
        preds.to_parquet(OUTDIR / f"preds_{name}.parquet")

        ic = daily_rank_ic(preds)
        inf = full_report(ic, horizon=HORIZON)
        dec = decile_analysis(preds)

        print(f"  IC {inf['ic_mean']:+.4f} | t iid {inf['tstat_iid']:+.2f}"
              f" | t NW {inf['tstat_newey_west']:+.2f}"
              f" | non-overlap IC {inf['nonoverlap_ic']:+.4f} t {inf['nonoverlap_tstat']:+.2f}")
        print(f"  n_eff {inf['n_effective']:.0f} of {len(ic)}"
              f" | boot 95% CI [{inf['boot_ci'][0]:+.4f}, {inf['boot_ci'][1]:+.4f}]"
              f" p={inf['boot_pvalue']:.4f}")
        print(f"  monotonicity {monotonicity(dec):+.2f}")

        pa = run_backtest(preds, horizon=HORIZON, quantile=0.1)
        pb = run_neutral_backtest(preds, sectors, horizon=HORIZON, beta_neutral=False)
        pc = run_neutral_backtest(preds, sectors, horizon=HORIZON, beta_neutral=True)
        for tag, bt in [("A mkt-rank ", pa), ("B sec-neut ", pb), ("C sec+beta ", pc)]:
            m = bt.metrics
            beta_txt = f"  beta {m['avg_portfolio_beta']:+.2f}" if "avg_portfolio_beta" in m else ""
            print(f"  {tag} sharpe {m['sharpe']:+.2f}  ret {m['annual_return']:+.2%}"
                  f"  turn {m['avg_turnover']:.2f}{beta_txt}")

        results[name] = {
            "label": label,
            "inference": {k: (list(v) if isinstance(v, tuple) else v) for k, v in inf.items()},
            "monotonicity": float(monotonicity(dec)),
            "deciles": {int(k): float(v) for k, v in dec.items()},
            "ic_by_year": {int(k): float(v) for k, v in ic_by_year(ic).items()},
            "portfolios": {
                tag: {k: float(v) for k, v in bt.metrics.items()}
                for tag, bt in [("A_market_rank", pa), ("B_sector_neutral", pb),
                                ("C_sector_beta_neutral", pc)]
            },
            "runtime_s": round(time.time() - t1, 1),
        }

    (OUTDIR / "results_005.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved results + prediction parquets to {OUTDIR}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
