"""Linear alpha baseline: Ridge on cross-sectionally normalized features.

NaNs are filled with 0 (= cross-sectional neutral) — only valid because the
006 feature set is z-scores/ranks centered at zero.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    model = Ridge(alpha=100.0)
    model.fit(train[feature_cols].fillna(0.0), train["target"])
    return pd.Series(model.predict(test[feature_cols].fillna(0.0)), index=test.index)
