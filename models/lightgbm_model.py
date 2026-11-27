"""Price-alpha model: LightGBM regressor on cross-sectional features."""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd


def make_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    model = make_model()
    model.fit(train[feature_cols], train["target"])
    return pd.Series(model.predict(test[feature_cols]), index=test.index)
