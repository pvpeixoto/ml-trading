"""Assemble the (date, symbol) feature panel from the family modules,
apply the point-in-time membership mask, and attach the three target flavours."""

from __future__ import annotations

import pandas as pd

from targets.residual import residual_target
from targets.returns import build_targets
from universe.membership import membership_mask
from universe.sectors import fetch_sectors

from . import dispersion, liquidity, momentum, reversal, volatility

FAMILIES = {
    "momentum": momentum,
    "reversal": reversal,
    "volatility": volatility,
    "liquidity": liquidity,
}


def build_panel(
    prices: dict[str, pd.DataFrame],
    horizon: int = 5,
    use_membership: bool = True,
) -> pd.DataFrame:
    closes = pd.DataFrame({s: df["close"] for s, df in prices.items()})

    # Equal-weight market and per-GICS-sector indices from the universe itself
    market_close = (1 + closes.pct_change().mean(axis=1)).cumprod()
    sectors = fetch_sectors()
    sector_close: dict[str, pd.Series] = {}
    for sector, members in sectors.groupby(sectors).groups.items():
        cols = [c for c in closes.columns if c in members]
        if cols:
            sector_close[sector] = (1 + closes[cols].pct_change().mean(axis=1)).cumprod()

    market_feats = dispersion.market_dispersion(closes)

    frames = []
    for sym, df in prices.items():
        feats = pd.concat(
            [mod.build(df, market_close) for mod in FAMILIES.values()], axis=1
        )
        sec = sector_close.get(sectors.get(sym))
        feats = feats.join(build_targets(df["close"], market_close, sec, horizon))
        feats["target_residual"] = residual_target(df["close"], market_close, sec, horizon)
        feats["symbol"] = sym
        frames.append(feats)

    panel = pd.concat(frames).set_index("symbol", append=True)

    if use_membership:
        mask = membership_mask(closes.index, list(prices))
        flat = mask.stack()
        flat.index.names = panel.index.names
        panel = panel[flat.reindex(panel.index, fill_value=False)]

    stock_features = [c for c in panel.columns if not c.startswith("target")]

    # Cross-sectional rank (0..1) per date for stock-level features
    ranked = panel.groupby(level=0)[stock_features].rank(pct=True)
    ranked.columns = [f"{c}_rank" for c in stock_features]
    panel = panel.join(ranked)

    # Market-level features are constant per date: join raw, never ranked
    panel = panel.join(market_feats, on=panel.index.names[0])

    return panel.dropna()
