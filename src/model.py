"""Walk-forward training: expanding window, purged gap between train and test.

Never uses future data: for each test block we train only on data that ends
HORIZON days before the block starts (purge), eliminating label leakage from
overlapping forward returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import pandas as pd

from .features import HORIZON


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame  # index (date, symbol), columns: pred, target
    importances: pd.DataFrame


def walk_forward(
    panel: pd.DataFrame,
    min_train_days: int = 504,   # ~2 years before first prediction
    test_days: int = 63,         # retrain quarterly
) -> WalkForwardResult:
    dates = panel.index.get_level_values(0).unique().sort_values()
    feature_cols = [c for c in panel.columns if c != "target"]

    preds, imps = [], []
    start = min_train_days
    while start < len(dates):
        test_dates = dates[start : start + test_days]
        train_end = dates[start - HORIZON - 1]  # purge overlap with the label window

        train = panel.loc[panel.index.get_level_values(0) <= train_end]
        test = panel.loc[panel.index.get_level_values(0).isin(test_dates)]
        if test.empty:
            break

        model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )
        model.fit(train[feature_cols], train["target"])

        block = test[["target"]].copy()
        block["pred"] = model.predict(test[feature_cols])
        preds.append(block)
        imps.append(pd.Series(model.feature_importances_, index=feature_cols))

        start += test_days

    return WalkForwardResult(
        predictions=pd.concat(preds),
        importances=pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).to_frame("importance"),
    )
