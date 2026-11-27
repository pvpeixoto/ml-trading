"""OpenBB Workspace custom backend exposing the ml-trading Alpha Factory
results as widgets (table/chart/markdown), served via:

    openbb-api --app workspace_app.py --name app --port 6901

Then in pro.openbb.co -> Connections -> Connect Backend:
    Name: ml-trading Alpha Factory
    Endpoint URL: http://127.0.0.1:6901

Widgets read directly from the frozen experiment artifacts in experiments/
(results_*.json, HYPOTHESIS_LOG.md) — no retraining happens here, this is a
read-only research dashboard over already-validated / already-rejected
hypotheses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

EXP = Path(__file__).parent / "experiments"

app = FastAPI(title="ml-trading Alpha Factory")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load(name: str) -> dict:
    return json.loads((EXP / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------ 3-question --
@app.get("/final_verdict")
async def final_verdict() -> list:
    """The 3-question framework applied to the whole research cycle:
    (1) Statistical alpha — IC>0 with robust inference?
    (2) Independent alpha — a second signal uncorrelated with the first?
    (3) Economic alpha — survives costs/turnover/neutralization/risk?
    Result for price+daily-fundamentals on S&P 500: YES / NO / NO."""
    r005 = _load("results_005.json")["005_63d_residual"]["inference"]
    r006a = _load("results_006.json")["006A_ridge"]
    mon = _load("results_price_alpha_monetization.json")
    best_sharpe = max(mon[k]["sharpe"] for k in ("equal", "vol_scaled", "hysteresis"))
    return [
        {
            "Question": "1. Statistical alpha (IC>0, robust inference)",
            "Answer": "YES (price only)",
            "Evidence": f"Price residual IC {r005['ic_mean']:+.3f}, "
                        f"t_NW {r005['tstat_newey_west']:+.2f}, "
                        f"boot p {r005['boot_pvalue']:.4f}",
        },
        {
            "Question": "2. Independent alpha (uncorrelated second signal)",
            "Answer": "NO",
            "Evidence": f"Fundamental rank-corr vs price ~0.01 (independent) but "
                        f"IC {r006a['inference']['ic_mean']:+.3f} itself not "
                        f"significant (p {r006a['inference']['boot_pvalue']:.2f})",
        },
        {
            "Question": "3. Economic alpha (survives costs/turnover/risk)",
            "Answer": "NO",
            "Evidence": f"Best of 3 portfolio constructions on frozen price "
                        f"alpha: Sharpe {best_sharpe:+.2f} (all negative)",
        },
    ]


# ---------------------------------------------------------------- summary --
@app.get("/hypothesis_summary")
async def hypothesis_summary() -> list:
    """Alpha Factory — every hypothesis tested so far, with its verdict.
    One row per experiment: IC, statistical significance (Newey-West t-stat
    and block-bootstrap p-value), and frozen status."""
    r005 = _load("results_005.json")["005_63d_residual"]
    r006a = _load("results_006.json")["006A_ridge"]
    r006b = _load("results_006.json")["006B_lightgbm"]
    r008 = _load("results_008.json")

    rows = [
        {
            "Experiment": "001-004 Sector rotation (price)",
            "Hypothesis": "Price features predict market-neutral 63d return",
            "IC": 0.033,
            "t (Newey-West)": 1.54,
            "Boot p-value": 0.056,
            "Status": "REJECTED",
        },
        {
            "Experiment": "005 Price residual alpha",
            "Hypothesis": "Price features predict 63d beta+sector-residual return",
            "IC": round(r005["inference"]["ic_mean"], 4),
            "t (Newey-West)": round(r005["inference"]["tstat_newey_west"], 2),
            "Boot p-value": round(r005["inference"]["boot_pvalue"], 4),
            "Status": "VALIDATED (benchmark)",
        },
        {
            "Experiment": "006A Fundamental alpha (Ridge)",
            "Hypothesis": "PIT fundamental level+change z-scores predict the same residual",
            "IC": round(r006a["inference"]["ic_mean"], 4),
            "t (Newey-West)": round(r006a["inference"]["tstat_newey_west"], 2),
            "Boot p-value": round(r006a["inference"]["boot_pvalue"], 4),
            "Status": "REJECTED",
        },
        {
            "Experiment": "006B Fundamental alpha (LightGBM)",
            "Hypothesis": "Same as 006A, non-linear model",
            "IC": round(r006b["inference"]["ic_mean"], 4),
            "t (Newey-West)": round(r006b["inference"]["tstat_newey_west"], 2),
            "Boot p-value": round(r006b["inference"]["boot_pvalue"], 4),
            "Status": "REJECTED",
        },
        {
            "Experiment": "008 Filing-event underreaction",
            "Hypothesis": "'Improve + price not yet reacted' has positive post-filing CAR",
            "IC": None,
            "t (Newey-West)": round(r008["improve_not_reacted"]["tstat"], 2),
            "Boot p-value": None,
            "Status": "REJECTED (opposite sign)",
        },
        {
            "Experiment": "008 d_fcf_margin quintile spread",
            "Hypothesis": "FCF-margin improvement predicts positive post-filing CAR21",
            "IC": None,
            "t (Newey-West)": round(r008["d_fcf_margin"]["tstat"], 2),
            "Boot p-value": None,
            "Status": "BORDERLINE (multiple-testing risk)",
        },
    ]
    return rows


# ------------------------------------------------------------- price alpha --
@app.get("/price_alpha_deciles")
async def price_alpha_deciles(
    model: Literal["005_63d_residual", "006A_ridge", "006B_lightgbm"] = "005_63d_residual",
) -> list:
    """Mean forward residual return by prediction decile (D1=worst .. D10=best).
    A monotonic staircase is evidence of real cross-sectional ranking structure."""
    data = _load("results_006.json") if model != "005_63d_residual" else _load("results_005.json")
    key = model if model != "005_63d_residual" else "005_63d_residual"
    deciles = data[key]["deciles"]
    return [
        {"Decile": int(k), "Mean forward residual return": round(v, 5)}
        for k, v in sorted(deciles.items(), key=lambda kv: int(kv[0]))
    ]


@app.get(
    "/price_alpha_ic_by_year",
    openapi_extra={"widget_config": {"type": "chart"}},
)
async def price_alpha_ic_by_year() -> dict:
    """Rank IC by calendar year for the validated Price Alpha (Experiment 005).
    Consistency across years matters more than the average — a signal that
    only worked in one year is not a signal."""
    from plotly.graph_objs import Bar, Figure, Layout

    ic_by_year = _load("results_005.json")["005_63d_residual"]["ic_by_year"]
    years = sorted(ic_by_year, key=int)
    values = [ic_by_year[y] for y in years]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in values]

    fig = Figure(
        data=[Bar(x=years, y=values, marker={"color": colors})],
        layout=Layout(
            title="Price Alpha (Exp. 005) — Rank IC by year",
            yaxis={"title": "Rank IC"},
            xaxis={"title": "Year"},
        ),
    )
    return fig.to_plotly_json()


@app.get(
    "/alpha_decay",
    openapi_extra={"widget_config": {"type": "chart"}},
)
async def alpha_decay() -> dict:
    """IC of the frozen Price Alpha predictions measured against forward
    sector-abnormal returns at increasing horizons. Shows how long the
    signal stays valid — used to pick the optimal holding period."""
    from plotly.graph_objs import Figure, Layout, Scatter

    decay = _load("results_price_alpha_monetization.json")["decay"]
    horizons = sorted(decay, key=int)
    ics = [decay[h]["ic"] for h in horizons]

    fig = Figure(
        data=[Scatter(x=[int(h) for h in horizons], y=ics, mode="lines+markers")],
        layout=Layout(
            title="Price Alpha decay — IC vs holding horizon (days)",
            xaxis={"title": "Days after prediction"},
            yaxis={"title": "Rank IC"},
        ),
    )
    return fig.to_plotly_json()


@app.get("/price_alpha_portfolios")
async def price_alpha_portfolios() -> list:
    """Net-of-cost backtest metrics for three portfolio constructions on the
    SAME frozen Price Alpha predictions (no retraining) — equal-weight,
    volatility-scaled, and cost-aware hysteresis rebalancing."""
    data = _load("results_price_alpha_monetization.json")
    rows = []
    for key, label in [("equal", "Equal-weight"), ("vol_scaled", "Volatility-scaled"),
                       ("hysteresis", "Cost-aware hysteresis")]:
        m = data[key]
        rows.append({
            "Construction": label,
            "Sharpe": round(m["sharpe"], 2),
            "Annual return": round(m["annual_return"], 4),
            "Annual vol": round(m["annual_vol"], 4),
            "Max drawdown": round(m["max_dd"], 4),
            "Avg turnover": round(m["avg_turnover"], 2),
        })
    return rows


# ------------------------------------------------------------- event study --
@app.get("/event_study_quintiles")
async def event_study_quintiles(
    feature: Literal[
        "d_rev_growth", "d_op_margin", "d_fcf_margin",
        "ni_growth", "surprise_rev", "surprise_ni",
    ] = "d_fcf_margin",
) -> list:
    """Experiment 008 — mean post-filing CAR[+1,+21] by quintile of a
    fundamental-change feature (Q1=worst change .. Q5=best change).
    16,566 S&P 500 filing events, 2016-2026."""
    r = _load("results_008.json")[feature]
    return [
        {"Quintile": int(q), "Mean CAR[+1,+21]": round(v, 5)}
        for q, v in sorted(r["quintiles_car21"].items(), key=lambda kv: int(kv[0]))
    ]


@app.get("/event_study_interaction")
async def event_study_interaction() -> list:
    """The central Experiment 008 test: fundamental improvement (revenue
    surprise) crossed with pre-event price reaction. The underreaction
    hypothesis predicted 'improve + not_reacted' to be the best cell — the
    result was the opposite sign."""
    cells = _load("results_008.json")["interaction"]
    labels = {
        "improve_not_reacted": ("Improving", "Not yet reacted"),
        "improve_reacted": ("Improving", "Already reacted"),
        "worsen_not_reacted": ("Worsening", "Not yet reacted"),
        "worsen_reacted": ("Worsening", "Already reacted"),
    }
    return [
        {
            "Fundamental surprise": labels[k][0],
            "Pre-event price": labels[k][1],
            "Mean CAR[+1,+21]": round(v["mean_car21"], 5),
            "N events": v["n"],
        }
        for k, v in cells.items()
    ]


# ------------------------------------------------------------------ log ----
@app.get("/hypothesis_log")
async def hypothesis_log() -> str:
    """The full frozen hypothesis log — every idea tested, its result, and
    why it was accepted or rejected. Read this before proposing a new
    experiment that resembles a rejected one."""
    return (EXP / "HYPOTHESIS_LOG.md").read_text(encoding="utf-8")
