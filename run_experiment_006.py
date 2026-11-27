"""Experiment 006 — Fundamental Alpha (PIT).

Hypothesis: point-in-time fundamental LEVEL + CHANGE features (normalized
market- and sector-cross-sectionally) explain the 63d residual return that
price features could not.

Deliberately minimal and perfectly comparable to 005:
  same universe (S&P 500 PIT), same period, same purged walk-forward,
  same target (target_residual, 63d), same costs.

  006A: Ridge      (is the relation linear?)
  006B: LightGBM   (does non-linearity add anything?)

Also computes independence vs the frozen price alpha (preds_005 parquet):
global rank correlation, correlation by year, and incremental IC of a
50/50 z-score ensemble.
"""

import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.inference import full_report
from evaluation.metrics import daily_rank_ic, decile_analysis, ic_by_year, monotonicity
from features import build_panel
from fundamentals.features import load_fundamental_panel
from ingestion.openbb_loader import load_prices
from models import lightgbm_model, ridge_model
from portfolio.neutral import run_neutral_backtest
from universe.sectors import fetch_sectors
from validation.walk_forward import run as walk_forward

HORIZON = 63
MIN_OBS = 800
UNIVERSE = Path(__file__).with_name("universe_sp500.txt").read_text().split()
OUTDIR = Path(__file__).with_name("experiments")


def zs(s: pd.Series) -> pd.Series:
    return s.groupby(level=0).transform(lambda x: (x - x.mean()) / x.std())


def main() -> None:
    t0 = time.time()
    prices = load_prices(UNIVERSE, start=date(2015, 1, 1), end=date(2026, 7, 17))
    prices = {s: df for s, df in prices.items() if len(df) >= MIN_OBS}
    sectors = fetch_sectors()
    print(f"{len(prices)} symbols usable")

    # price panel only for targets/beta/membership (features discarded)
    price_panel = build_panel(prices, horizon=HORIZON, use_membership=True)
    targets = price_panel[["target_residual", "target_abs", "beta_63d"]]

    fund = load_fundamental_panel(prices, sectors)
    feature_cols = [c for c in fund.columns if c.endswith(("_mz", "_sz"))]
    panel = fund[feature_cols].join(targets, how="inner")
    # require at least some fundamental coverage on the row
    panel = panel[panel[feature_cols].notna().mean(axis=1) > 0.5]
    print(f"fundamental panel {panel.shape[0]:,} rows x {len(feature_cols)} features"
          f"  ({time.time()-t0:.0f}s)")

    price_preds = pd.read_parquet(OUTDIR / "preds_005_63d_residual.parquet")

    results = {}
    for name, model_fn in [("006A_ridge", ridge_model.fit_predict),
                           ("006B_lightgbm", lightgbm_model.fit_predict)]:
        t1 = time.time()
        print(f"\n=== {name} ===")
        preds = walk_forward(
            panel, horizon=HORIZON, label="target_residual",
            carry_cols=("beta_63d",), model_fn=model_fn, feature_cols=feature_cols,
        )
        preds.to_parquet(OUTDIR / f"preds_{name}.parquet")

        ic = daily_rank_ic(preds)
        inf = full_report(ic, horizon=HORIZON)
        dec = decile_analysis(preds)
        print(f"  IC {inf['ic_mean']:+.4f} | t NW {inf['tstat_newey_west']:+.2f}"
              f" | non-overlap t {inf['nonoverlap_tstat']:+.2f}"
              f" | boot p {inf['boot_pvalue']:.4f} | mono {monotonicity(dec):+.2f}")

        # independence vs frozen price alpha
        both = preds[["pred"]].rename(columns={"pred": "fund"}).join(
            price_preds[["pred"]].rename(columns={"pred": "price"}), how="inner"
        )
        rank_corr = float(
            both.groupby(level=0)
            .apply(lambda d: d["fund"].rank().corr(d["price"].rank()))
            .mean()
        )
        print(f"  rank-corr vs price alpha: {rank_corr:+.3f}  ({len(both):,} common rows)")

        # 50/50 z-score ensemble on common rows
        ens = both.copy()
        ens["pred"] = 0.5 * zs(ens["fund"]) + 0.5 * zs(ens["price"])
        ens = ens.join(preds[["target", "target_abs", "beta_63d"]], how="left")
        ic_ens = daily_rank_ic(ens)
        inf_ens = full_report(ic_ens, horizon=HORIZON)
        print(f"  ensemble IC {inf_ens['ic_mean']:+.4f} | t NW {inf_ens['tstat_newey_west']:+.2f}"
              f" | boot p {inf_ens['boot_pvalue']:.4f}")

        pc = run_neutral_backtest(preds, sectors, horizon=HORIZON, beta_neutral=True)
        pce = run_neutral_backtest(ens, sectors, horizon=HORIZON, beta_neutral=True)
        print(f"  C sec+beta fund-only sharpe {pc.metrics['sharpe']:+.2f}"
              f"  ret {pc.metrics['annual_return']:+.2%}")
        print(f"  C sec+beta ensemble  sharpe {pce.metrics['sharpe']:+.2f}"
              f"  ret {pce.metrics['annual_return']:+.2%}")

        results[name] = {
            "inference": {k: (list(v) if isinstance(v, tuple) else v) for k, v in inf.items()},
            "monotonicity": float(monotonicity(dec)),
            "deciles": {int(k): float(v) for k, v in dec.items()},
            "ic_by_year": {int(k): float(v) for k, v in ic_by_year(ic).items()},
            "rank_corr_vs_price": rank_corr,
            "ensemble_inference": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in inf_ens.items()
            },
            "portfolio_C_fund": {k: float(v) for k, v in pc.metrics.items()},
            "portfolio_C_ensemble": {k: float(v) for k, v in pce.metrics.items()},
            "runtime_s": round(time.time() - t1, 1),
        }

    (OUTDIR / "results_006.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUTDIR}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
