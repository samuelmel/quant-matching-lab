# Multi-Asset Matching Engine & Microstructure Quant Lab

Laboratório quantitativo determinístico de simulação, treino de microestrutura e Paper Trading ao vivo para múltiplos mercados (**Cripto Perpétuo/Spot OKX**, **Futuros B3 `WIN_FUT`** e **Forex `EURUSD`**).

## Arquitetura

- **Core Matching Engine (`services/engine/` — C# / .NET 10 LTS):**
  - Aritmética de ponto fixo (`Int64` em disco + `Int128` nas contas intermediárias com arredondamento conservador).
  - `MarketBookL2`: `SortedDictionary` com comparador descendente em `bids`, `Shadow Depletion` com TTL e detecção de gaps/livro cruzado (`DEGRADED`).
  - `BotBook`: Slab/Arena `BotOrderNode[]` com lista duplamente encadeada intrusiva **O(1)**, `Queue Position` (`conservative`/`proportional`) e `Price-Through`.
  - `DelayQueues`: latência bidirecional (`feed_latency`, `order_latency` + jitter determinístico `Xoshiro256++`, e `ReturnDelayQueue` para `OrderAck`/`CancelAck`/`CancelReject`/`Fill`).
  - `Features.cs` + `Inference.cs` + `Strategy.cs`: extrator único de features L1/L2 (zero *train-serving skew*), inferência ONNX in-process (`Microsoft.ML.OnnxRuntime`), execução **Maker-First**, barreiras **Triple Barrier** (`TP`, `SL`, `VERTICAL_TIMEOUT`, `EOD_FLATTEN`), cooldown pós-saída e trava de 3 stops consecutivos.
  - `PaperLiveRunner.cs`: modo **Paper Trading ao vivo** conectado direto ao WebSocket público da **OKX v5** (`books` 400 níveis + `trades`).
- **Pipeline de ML & Analytics (`services/ml_pipeline/` — Python + `uv` + Polars + DuckDB):**
  - `labeling.py`: *Triple Barrier Method* ajustado aos custos.
  - `trainer.py`: *Purged Walk-Forward Validation* com embargo + LightGBM regularizado -> exportação `.onnx` (sem `zipmap`) + `.meta.json`.
  - `champion_challenger.py`: treino multi-dia e promoção automática fora da amostra (*Champion vs Challenger*).
  - `report.py`: relatório analítico DuckDB sobre `fills.parquet` + `equity_curve.parquet` incluindo **Max Drawdown Mark-to-Market** e **Deflated Sharpe Ratio (DSR)**.
- **Conectores (`services/connectors/`):** OKX v5 (WebSocket L2 + carga histórica diária Perp/Spot), Binance Perp, Equities/Futures CSV e Forex L1.
- **Infraestrutura:** Podman (`podman-compose.yml` + `podman-compose.selinux.yml`) e `Makefile`.

## Início Rápido

```bash
# Instalar dependências (uv + .NET 10)
make setup

# Rodar bateria completa de testes xUnit (8 critérios de aceitação)
make test

# Pipeline end-to-end com dados sintéticos
make e2e

# Teste multi-dia real da OKX (Walk-Forward fora da amostra + Champion vs Challenger)
make champion-challenger

# Paper Trading ao vivo no WebSocket da OKX (zero dinheiro real em risco)
make paper-live
```
