"""Statistical inference for autocorrelated IC series.

Overlapping H-day labels make consecutive daily ICs share ~(H-1)/H of their
information: the iid t-stat is inflated. Four estimators that should converge
if the signal is real:

1. iid t-stat (reported for reference only)
2. Newey-West t-stat (HAC variance, lags = horizon)
3. non-overlapping IC (one observation every `horizon` trading days)
4. circular block bootstrap CI (block length = horizon)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def iid_tstat(ic: pd.Series) -> float:
    return float(ic.mean() / (ic.std() / np.sqrt(len(ic))))


def newey_west_tstat(ic: pd.Series, lags: int) -> float:
    """t-stat of the mean with HAC (Bartlett kernel) long-run variance."""
    x = ic.to_numpy() - ic.mean()
    n = len(x)
    gamma0 = float(x @ x) / n
    lrv = gamma0
    for k in range(1, min(lags, n - 1) + 1):
        gamma_k = float(x[:-k] @ x[k:]) / n
        lrv += 2 * (1 - k / (lags + 1)) * gamma_k
    se = np.sqrt(lrv / n)
    return float(ic.mean() / se)


def effective_sample_size(ic: pd.Series, max_lag: int) -> float:
    """n_eff = n / (1 + 2*sum(autocorr)) — how many independent obs we really have."""
    x = ic.to_numpy() - ic.mean()
    n = len(x)
    var = float(x @ x) / n
    rho_sum = 0.0
    for k in range(1, min(max_lag, n - 1) + 1):
        rho = (float(x[:-k] @ x[k:]) / n) / var
        if rho <= 0:
            break
        rho_sum += rho
    return n / (1 + 2 * rho_sum)


def nonoverlapping_ic(ic: pd.Series, horizon: int) -> dict:
    """Sample the IC series every `horizon` trading days; average the
    estimates over all possible phase offsets to not waste data."""
    means, tstats = [], []
    for offset in range(horizon):
        sub = ic.iloc[offset::horizon]
        if len(sub) > 10:
            means.append(sub.mean())
            tstats.append(sub.mean() / (sub.std() / np.sqrt(len(sub))))
    return {
        "ic_mean": float(np.mean(means)),
        "tstat_mean": float(np.mean(tstats)),
        "n_per_series": len(ic) // horizon,
    }


def block_bootstrap_ci(
    ic: pd.Series, block: int, n_boot: int = 2000, seed: int = 42
) -> dict:
    """Circular block bootstrap CI for the mean IC."""
    rng = np.random.default_rng(seed)
    x = ic.to_numpy()
    n = len(x)
    n_blocks = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
        means[b] = x[idx[:n]].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value_onesided": float((means <= 0).mean()),
    }


def full_report(ic: pd.Series, horizon: int) -> dict:
    boot = block_bootstrap_ci(ic, block=horizon)
    nov = nonoverlapping_ic(ic, horizon)
    return {
        "ic_mean": float(ic.mean()),
        "tstat_iid": iid_tstat(ic),
        "tstat_newey_west": newey_west_tstat(ic, lags=horizon),
        "n_effective": effective_sample_size(ic, max_lag=3 * horizon),
        "nonoverlap_ic": nov["ic_mean"],
        "nonoverlap_tstat": nov["tstat_mean"],
        "boot_ci": (boot["ci_low"], boot["ci_high"]),
        "boot_pvalue": boot["p_value_onesided"],
    }
