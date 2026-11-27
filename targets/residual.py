"""Residual-return target: strip market beta and sector factor exposure.

r_i,t = a + b_mkt * mkt_t + b_sec * (sec_t - mkt_t) + eps_i,t

Betas are estimated on a TRAILING 252d window (data through t only), then the
target is the forward H-day return minus the beta-explained part:

    residual_fwd = fwd_ret - b_mkt(t) * fwd_mkt - b_sec(t) * fwd_sec_excess

More rigorous than `stock - sector`: two stocks in the same sector can carry
very different betas. The sector regressor is orthogonalized against the
market (sector excess) to keep the 2x2 system well-conditioned.
"""

from __future__ import annotations

import pandas as pd

BETA_WINDOW = 252


def _rolling_two_factor_betas(
    ret: pd.Series, mkt_ret: pd.Series, sec_excess: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Closed-form rolling OLS with two regressors via rolling covariances."""
    w = BETA_WINDOW
    v1 = mkt_ret.rolling(w).var()
    v2 = sec_excess.rolling(w).var()
    c12 = mkt_ret.rolling(w).cov(sec_excess)
    cy1 = ret.rolling(w).cov(mkt_ret)
    cy2 = ret.rolling(w).cov(sec_excess)
    det = v1 * v2 - c12**2
    b_mkt = (cy1 * v2 - cy2 * c12) / det
    b_sec = (cy2 * v1 - cy1 * c12) / det
    # clip pathological estimates (thin sectors, near-singular windows)
    return b_mkt.clip(-3, 5), b_sec.clip(-3, 5)


def residual_target(
    close: pd.Series,
    market_close: pd.Series,
    sector_close: pd.Series | None,
    horizon: int,
) -> pd.Series:
    mkt = market_close.reindex(close.index)
    ret, mkt_ret = close.pct_change(), mkt.pct_change()

    fwd = close.pct_change(horizon).shift(-horizon)
    fwd_mkt = mkt.pct_change(horizon).shift(-horizon)

    if sector_close is None:
        beta = ret.rolling(BETA_WINDOW).cov(mkt_ret) / mkt_ret.rolling(BETA_WINDOW).var()
        return fwd - beta.clip(-3, 5) * fwd_mkt

    sec = sector_close.reindex(close.index)
    sec_excess = sec.pct_change() - mkt_ret
    fwd_sec_excess = sec.pct_change(horizon).shift(-horizon) - fwd_mkt

    b_mkt, b_sec = _rolling_two_factor_betas(ret, mkt_ret, sec_excess)
    return fwd - b_mkt * fwd_mkt - b_sec * fwd_sec_excess
