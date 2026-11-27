"""Purged walk-forward: expanding train window, quarterly test blocks.

Leakage guarantees, asserted per block before any model is fit:
1. max(train feature date) < min(test feature date)          (no time overlap)
2. max(train feature date) + horizon < min(test feature date) (label window of
   every training row ends strictly before the test block starts — the purge)
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from models.lightgbm_model import fit_predict


def _assert_no_leakage(
    train_dates: pd.DatetimeIndex, test_dates: pd.DatetimeIndex,
    all_dates: pd.DatetimeIndex, horizon: int,
) -> None:
    last_train, first_test = train_dates.max(), test_dates.min()
    assert last_train < first_test, "train/test overlap in time"
    # label of the last training row spans `horizon` trading days after it
    label_end_pos = all_dates.get_loc(last_train) + horizon
    label_end = all_dates[min(label_end_pos, len(all_dates) - 1)]
    assert label_end < first_test, (
        f"purge violated: train label window ends {label_end.date()}, "
        f"test starts {first_test.date()}"
    )


def run(
    panel: pd.DataFrame,
    horizon: int,
    label: str = "target_market_neutral",
    min_train_days: int = 504,
    test_days: int = 63,
    carry_cols: tuple[str, ...] = (),
    model_fn: Callable = fit_predict,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Out-of-sample predictions indexed by (date, symbol):
    columns [pred, target, target_abs, *carry_cols] where `target` is the
    chosen label. `carry_cols` are copied through untouched (e.g. beta_63d
    for portfolio construction)."""
    dates = panel.index.get_level_values(0).unique().sort_values()
    if feature_cols is None:
        feature_cols = [c for c in panel.columns if not c.startswith("target")]
    work = panel.copy()
    work["target"] = panel[label]

    blocks = []
    start = min_train_days
    while start < len(dates):
        test_dates = dates[start : start + test_days]
        train_end = dates[start - horizon - 1]

        train = work.loc[work.index.get_level_values(0) <= train_end]
        test = work.loc[work.index.get_level_values(0).isin(test_dates)]
        if test.empty:
            break

        _assert_no_leakage(
            train.index.get_level_values(0).unique(),
            test.index.get_level_values(0).unique(),
            dates, horizon,
        )

        block = test[["target", "target_abs", *carry_cols]].copy()
        block["pred"] = model_fn(train, test, feature_cols)
        blocks.append(block)
        start += test_days

    return pd.concat(blocks)
