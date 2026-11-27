# ML for Trading — em cima do OpenBB Platform

Pipeline de machine learning para trading construído sobre a arquitetura de
providers do OpenBB (padrão `Fetcher`: TransformQuery → ExtractData →
TransformData), usando o provider `yfinance` (sem chave de API).

## Estrutura

```
ml-trading/
├── run.py              # orquestra tudo: dados → features → modelo → backtest
├── src/
│   ├── data.py         # OHLCV via YFinanceEquityHistoricalFetcher, cache em parquet
│   ├── features.py     # momentum, volatilidade, RSI, ranks cross-sectional; alvo = retorno 5d à frente
│   ├── model.py        # LightGBM com walk-forward (janela expansiva + purga anti-leakage)
│   └── backtest.py     # long-short top/bottom 20%, custos de 10 bps por turnover
└── cache/              # dados baixados (parquet)
```

## Rodar

```powershell
.venv\Scripts\python.exe run.py
```

## Decisões anti-overfitting

- **Walk-forward purgado**: o treino termina `HORIZON` dias antes do bloco de
  teste, eliminando vazamento dos retornos futuros sobrepostos.
- **Ranks cross-sectional**: o modelo vê posições relativas por data, não
  níveis absolutos — robusto a mudanças de regime.
- **Métrica honesta**: Rank IC (Spearman) out-of-sample + backtest com custos.

## Avisos

Projeto educacional/de pesquisa. Backtests não garantem resultado futuro e
isto não é recomendação de investimento.
