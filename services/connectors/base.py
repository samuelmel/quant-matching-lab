"""Abstract MarketConnector interface and Hive-partitioned ZSTD Parquet writers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import polars as pl
import yaml


L2_SCHEMA = {
    "ts_exchange_ns": pl.Int64,
    "ts_local_ns": pl.Int64,
    "symbol": pl.String,
    "event_type": pl.UInt8,
    "side": pl.UInt8,
    "price_raw": pl.Int64,
    "qty_raw": pl.Int64,
    "sequence_id": pl.UInt64,
}

TRADES_SCHEMA = {
    "ts_exchange_ns": pl.Int64,
    "ts_local_ns": pl.Int64,
    "symbol": pl.String,
    "trade_id": pl.UInt64,
    "price_raw": pl.Int64,
    "qty_raw": pl.Int64,
    "aggressor_side": pl.UInt8,
}


class MarketConnector(ABC):
    def __init__(self, symbol: str, config_dir: Path, data_dir: Path) -> None:
        self.symbol = symbol
        self.config_dir = config_dir
        self.data_dir = data_dir
        with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
            self.inst_cfg: dict[str, Any] = yaml.safe_load(f)["instruments"][symbol]
        self.price_scale = int(self.inst_cfg["price_scale"])
        self.qty_scale = int(self.inst_cfg["qty_scale"])

    def to_price_raw(self, value: float | str) -> int:
        return int(round(float(value) * self.price_scale))

    def to_qty_raw(self, value: float | str) -> int:
        return int(round(float(value) * self.qty_scale))

    def write_l2_batch(self, rows: list[tuple], date_str: str, part_idx: int = 0) -> Path:
        out_dir = self.data_dir / "raw" / "l2_book" / f"symbol={self.symbol}" / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"part-{part_idx:03d}.parquet"
        df = pl.DataFrame(rows, schema=L2_SCHEMA, orient="row")
        df.write_parquet(out_path, compression="zstd")
        return out_path

    def write_trades_batch(self, rows: list[tuple], date_str: str, part_idx: int = 0) -> Path:
        out_dir = self.data_dir / "raw" / "trades" / f"symbol={self.symbol}" / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"part-{part_idx:03d}.parquet"
        df = pl.DataFrame(rows, schema=TRADES_SCHEMA, orient="row")
        df.write_parquet(out_path, compression="zstd")
        return out_path

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError
