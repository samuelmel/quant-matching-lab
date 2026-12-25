SYMBOL ?= BTCUSDT_PERP
DATE ?= 2026-12-24
RUN_ID ?= baseline_001
PYTHON ?= .venv/bin/python

.PHONY: setup test build synthetic export-features train replay report e2e podman-build

setup:
	uv venv .venv
	uv pip install --python $(PYTHON) polars duckdb lightgbm onnxmltools onnx onnxruntime pyarrow pyyaml numpy scikit-learn websockets aiohttp
	dotnet restore services/engine/QuantEngine.slnx

test:
	dotnet test services/engine/QuantEngine.slnx --verbosity normal
	$(PYTHON) services/ml_pipeline/test_dsr.py

build:
	dotnet build services/engine/src/QuantEngine.csproj -c Release

synthetic:
	$(PYTHON) services/ml_pipeline/generate_synthetic_data.py --symbol $(SYMBOL) --date $(DATE) --config-dir config --data-dir data

export-features:
	dotnet run --project services/engine/src/QuantEngine.csproj -c Release -- export-features --symbol $(SYMBOL) --date $(DATE) --config-dir config --data-dir data

train:
	$(PYTHON) services/ml_pipeline/trainer.py --mode l2 --symbol $(SYMBOL) --date $(DATE) --config-dir config --data-dir data

replay:
	dotnet run --project services/engine/src/QuantEngine.csproj -c Release -- replay --symbol $(SYMBOL) --date $(DATE) --run-id $(RUN_ID) --config-dir config --data-dir data

report:
	$(PYTHON) services/ml_pipeline/report.py --run-id $(RUN_ID) --symbol $(SYMBOL) --config-dir config --data-dir data

collect-okx:
	$(PYTHON) services/connectors/okx_l2.py --mode ws --symbol $(SYMBOL) --date $(DATE) --duration-s 30 --config-dir config --data-dir data

load-okx-history:
	$(PYTHON) services/connectors/okx_l2.py --mode history --symbol $(SYMBOL) --date $(DATE) --days 1 --config-dir config --data-dir data

champion-challenger-eth-bars-30d:
	$(PYTHON) services/ml_pipeline/champion_challenger.py --symbol ETHUSDT_PERP --train-days 21 --eval-days 9 --end-date 2026-12-23 --config-dir config --data-dir data

champion-challenger-eth-bars-90d:
	$(PYTHON) services/ml_pipeline/champion_challenger.py --symbol ETHUSDT_PERP --train-days 60 --eval-days 30 --end-date 2026-12-23 --config-dir config --data-dir data

ab-primary-eth-90d:
	$(PYTHON) services/ml_pipeline/ab_primary_90d.py --symbol ETHUSDT_PERP --days 90 --warmup-days 7 --end-date 2026-12-23 --config-dir config --data-dir data

paper-live:
	dotnet run --project services/engine/src/QuantEngine.csproj -c Release -- paper-live --symbol $(SYMBOL) --run-id paper_live_001 --duration-s 30 --config-dir config --data-dir data

paper-live-24h:
	dotnet run --project services/engine/src/QuantEngine.csproj -c Release -- paper-live --symbol ETHUSDT_PERP --run-id paper_live_eth_24h --duration-s 86400 --config-dir config --data-dir data

e2e: test synthetic export-features train replay report

podman-build:
	podman-compose build
