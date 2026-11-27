# Hypothesis Log — frozen results

## FINAL VERDICT — price + daily fundamentals on S&P 500 (2015-2026)

Three-question framework: (1) statistical alpha — IC>0 with robust inference?
(2) independent alpha — a second signal uncorrelated with the first? (3)
economic alpha — survives costs/turnover/neutralization/risk?

| Question | Answer | Evidence |
|---|---|---|
| 1. Statistical alpha | **YES** (price only) | Exp 005: IC +0.030, t_NW +3.39, boot p 0.0005. Sector rotation, fundamentals, event-study all failed this gate. |
| 2. Independent alpha | **NO** | Fundamental (006) rank-corr vs price ~0.01 (genuinely independent) but itself not significant (p 0.20-0.33) — nothing real to add. Best ensemble incremental IC +0.0008 (noise). |
| 3. Economic alpha | **NO** | The one validated signal (price residual) monetized negative in all 3 portfolio constructions (Sharpe -0.09 to -0.17). Decile spread (0.64%/63d) too small to survive 10bps costs. |

**Result: YES / NO / NO.** Signal exists, is statistically real, does not pay
for itself. This closes "price + daily-state SEC fundamentals on large-cap
S&P 500" as not implementable in this form — not a failed process, the
process working as intended (falsified with discipline instead of chasing
an inflated backtest). See analysis_price_alpha.py and run_experiment_006.py
outputs for full evidence chain.


Cada hipótese testada fica registrada aqui com seu veredito. Não re-testar
hipóteses rejeitadas sem uma mudança material e explícita no mecanismo.

## price_alpha_v1 — Experiment 005 — STATUS: VALIDATED (benchmark)
- Hypothesis: cross-sectional price features predict 63d residual returns.
- Result: IC +0.030, t_NW +3.39, boot p 0.0005. Statistically real.
- Caveat: economically small standalone (D10-D1 residual spread 0.64%/63d).
- Artifact: experiments/preds_005_63d_residual.parquet (OOS, frozen).

## sector_rotation_price — Experiments 001-004 — STATUS: REJECTED
- Hypothesis: price features predict market-neutral 63d returns (incl. sector tilts).
- Result: IC +0.033 but t_NW +1.54, boot p 0.056 — not distinguishable from zero.
- Lesson: overlapping-label autocorrelation inflated the naive t-stat 5x.

## fundamental_snapshot_v1 — Experiment 006 — STATUS: REJECTED
- Hypothesis: PIT fundamental levels + 252d changes (market/sector z-scores),
  carried daily as state, predict 63d residual returns.
- Result: Ridge IC +0.013 (p 0.20), LGBM +0.005 (p 0.33); rank-corr vs price
  alpha ~0.01 (independent); incremental IC of best ensemble +0.0008 => no
  incremental alpha. Linear >= non-linear.
- NOT a claim that fundamentals carry no information — only that this
  temporal mechanism (daily stale state) does not convert it into signal.

## fundamental_event_v1 — Experiment 008 — STATUS: REJECTED (headline)
- Hypothesis: the market underreacts to newly FILED fundamental changes;
  post-filing CAR predictable from change magnitude / historical surprise,
  especially with no pre-event price reaction.
- Result (16,566 events, 2016-2026, clustered t by quarter):
  - Headline interaction "improvement + not reacted" = -0.36% CAR21 (t -2.59):
    OPPOSITE sign — no underreaction; if anything the non-reaction was right.
  - d_rev_growth Q5-Q1 = -0.48% (t -2.08, mono -0.9): growth acceleration is
    SOLD post-filing (reversal-like), not bought.
  - d_fcf_margin Q5-Q1 = +0.56% (t +2.46, mono +0.90): the only positive
    borderline signal. CAUTION: best of 6 features tested — multiple-testing
    risk; requires pre-registered follow-up before any status upgrade.
  - All other features null.
- Artifact: experiments/events_008.parquet, results_008.json.

## price_alpha_monetization — STATUS: NEGATIVE
- Alpha decay (frozen 005 preds vs sector-abnormal fwd returns): IC builds to
  21d (+0.014, t 1.56) then decays by 63d (+0.006, t 0.5). Optimal holding
  ~21d, not 63d.
- Portfolio constructions at 63d rebalance (equal / vol-scaled / hysteresis):
  all Sharpe ~ -0.1 to -0.2. The 63d-trained signal measured on
  sector-abnormal terms is too weak to monetize in any construction tried.
- Untested: 21d rebalance implementation of the same signal (decay suggests
  it; would need retraining at 21d or holding-period change only).
