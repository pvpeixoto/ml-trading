"""Monetization of the frozen Price Alpha (preds_005) — NO retraining.

1. Alpha decay: IC of the frozen predictions against sector-abnormal forward
   returns at 1/5/10/21/63/126d — how long does the signal stay valid?
2. Portfolio constructions on the same frozen predictions:
     A equal-weight sector+beta-neutral (baseline from 005)
     B volatility-scaled weights (w ~ rank / vol)
     C cost-aware hysteresis (enter top/bottom 10%, exit only outside 30%)
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.inference import full_report, newey_west_tstat
from ingestion.openbb_loader import load_prices
from universe.sectors import fetch_sectors

OUTDIR = Path(__file__).with_name("experiments")
UNIVERSE = Path(__file__).with_name("universe_sp500.txt").read_text().split()
HORIZONS = [1, 5, 10, 21, 63, 126]


def sector_abnormal_returns(prices: dict, sectors: pd.Series) -> pd.DataFrame:
    closes = pd.DataFrame({s: df["close"] for s, df in prices.items()})
    rets = closes.pct_change()
    out = {}
    for sector, members in sectors.groupby(sectors).groups.items():
        cols = [c for c in closes.columns if c in members]
        if not cols:
            continue
        sec_ret = rets[cols].mean(axis=1)
        for c in cols:
            out[c] = rets[c] - sec_ret
    return pd.DataFrame(out)


def main() -> None:
    prices = load_prices(UNIVERSE, start=date(2015, 1, 1), end=date(2026, 7, 17))
    prices = {s: df for s, df in prices.items() if len(df) >= 800}
    sectors = fetch_sectors()
    preds = pd.read_parquet(OUTDIR / "preds_005_63d_residual.parquet")
    abn = sector_abnormal_returns(prices, sectors)

    # ---------- 1. alpha decay ----------
    print("=== ALPHA DECAY (IC of frozen preds vs sector-abnormal fwd returns) ===")
    decay = {}
    pred_wide = preds["pred"].unstack()
    for h in HORIZONS:
        fwd = (1 + abn).rolling(h).apply(np.prod, raw=True).shift(-h) - 1
        fwd = fwd.reindex(index=pred_wide.index, columns=pred_wide.columns)
        ics = []
        for dt in pred_wide.index:
            p, f = pred_wide.loc[dt], fwd.loc[dt]
            m = p.notna() & f.notna()
            if m.sum() > 30:
                ics.append(p[m].rank().corr(f[m].rank()))
        ic = pd.Series(ics)
        t_nw = newey_west_tstat(ic, lags=h)
        decay[h] = {"ic": float(ic.mean()), "t_nw": float(t_nw)}
        print(f"  {h:4d}d  IC {ic.mean():+.4f}  t_NW {t_nw:+.2f}")

    # ---------- 2. portfolio constructions ----------
    print("\n=== PORTFOLIO CONSTRUCTIONS (frozen preds, 63d rebalance, 10bps) ===")
    vol = pd.DataFrame(
        {s: df["close"].pct_change().rolling(21).std() for s, df in prices.items()}
    )
    dates = preds.index.get_level_values(0).unique().sort_values()
    rebal = dates[::63]
    sec_map = sectors

    def run_variant(mode: str) -> dict:
        prev_w = pd.Series(dtype=float)
        rets, turns = [], []
        for dt in rebal:
            day = preds.loc[dt].copy()
            day["sector"] = sec_map.reindex(day.index)
            day = day.dropna(subset=["sector"])
            ranked = day.groupby("sector")["pred"].rank(pct=True)

            if mode == "hysteresis" and len(prev_w):
                hold_long = prev_w[prev_w > 0].index.intersection(day.index)
                hold_short = prev_w[prev_w < 0].index.intersection(day.index)
                longs = set(ranked[ranked >= 0.9].index) | {
                    s for s in hold_long if ranked.get(s, 0) >= 0.7
                }
                shorts = set(ranked[ranked <= 0.1].index) | {
                    s for s in hold_short if ranked.get(s, 1) <= 0.3
                }
            else:
                longs = set(ranked[ranked >= 0.8].index)
                shorts = set(ranked[ranked <= 0.2].index)

            w = pd.Series(0.0, index=day.index)
            if mode == "vol_scaled":
                iv = 1.0 / vol.loc[dt].reindex(day.index).clip(lower=0.005)
                w[list(longs)] = iv[list(longs)]
                w[list(shorts)] = -iv[list(shorts)]
            else:
                w[list(longs)] = 1.0
                w[list(shorts)] = -1.0
            pos, neg = w[w > 0].sum(), -w[w < 0].sum()
            if pos == 0 or neg == 0:
                continue
            w[w > 0] /= pos
            w[w < 0] /= neg

            beta = day["beta_63d"].clip(-1, 3)
            lb = (w[w > 0] * beta[w > 0]).sum()
            sb = -(w[w < 0] * beta[w < 0]).sum()
            if sb > 0.1:
                w[w < 0] *= lb / sb

            turn = w.sub(prev_w, fill_value=0).abs().sum()
            gross = (w * day["target_abs"]).sum()
            rets.append(gross - turn * 10 / 10_000)
            turns.append(turn)
            prev_w = w

        r = pd.Series(rets)
        ppy = 252 / 63
        ann = (1 + r).prod() ** (ppy / len(r)) - 1
        vol_a = r.std() * np.sqrt(ppy)
        eq = (1 + r).cumprod()
        return {
            "sharpe": float(ann / vol_a) if vol_a > 0 else np.nan,
            "annual_return": float(ann),
            "annual_vol": float(vol_a),
            "max_dd": float((eq / eq.cummax() - 1).min()),
            "avg_turnover": float(np.mean(turns)),
        }

    out = {"decay": decay}
    for mode, tag in [("equal", "A equal-weight"), ("vol_scaled", "B vol-scaled"),
                      ("hysteresis", "C hysteresis")]:
        m = run_variant(mode)
        out[mode] = m
        print(f"  {tag:16s} sharpe {m['sharpe']:+.2f}  ret {m['annual_return']:+.2%}"
              f"  vol {m['annual_vol']:.2%}  maxDD {m['max_dd']:.1%}"
              f"  turnover {m['avg_turnover']:.2f}")

    (OUTDIR / "results_price_alpha_monetization.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
