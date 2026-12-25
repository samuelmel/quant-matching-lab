"""Generic Equities / Futures L2 CSV -> Parquet adapter (e.g. B3 WIN_FUT, NYSE)."""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from base import MarketConnector


class EquitiesL2Connector(MarketConnector):
    """
    Converts CSV files containing L2 updates and/or trades into Hive-partitioned ZSTD Parquet.
    Expected L2 CSV columns: ts_exchange_ns,ts_local_ns,event_type,side,price,qty,sequence_id
    Expected Trades CSV columns: ts_exchange_ns,ts_local_ns,trade_id,price,qty,aggressor_side
    """

    def run(self, date_str: str, l2_csv: Path | None = None, trades_csv: Path | None = None) -> None:
        if l2_csv and l2_csv.exists():
            df = pl.read_csv(l2_csv)
            rows = [
                (
                    int(r["ts_exchange_ns"]),
                    int(r["ts_local_ns"]),
                    self.symbol,
                    int(r["event_type"]),
                    int(r["side"]),
                    self.to_price_raw(r["price"]),
                    self.to_qty_raw(r["qty"]),
                    int(r["sequence_id"]),
                )
                for r in df.iter_rows(named=True)
            ]
            out = self.write_l2_batch(rows, date_str, 0)
            print(f"[equities_l2] Wrote {len(rows)} L2 rows -> {out}")

        if trades_csv and trades_csv.exists():
            df = pl.read_csv(trades_csv)
            rows = [
                (
                    int(r["ts_exchange_ns"]),
                    int(r["ts_local_ns"]),
                    self.symbol,
                    int(r["trade_id"]),
                    self.to_price_raw(r["price"]),
                    self.to_qty_raw(r["qty"]),
                    int(r["aggressor_side"]),
                )
                for r in df.iter_rows(named=True)
            ]
            out = self.write_trades_batch(rows, date_str, 0)
            print(f"[equities_l2] Wrote {len(rows)} trade rows -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Equities/Futures L2 CSV -> Parquet adapter")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--l2-csv", type=Path, default=None)
    parser.add_argument("--trades-csv", type=Path, default=None)
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    args = parser.parse_args()

    conn = EquitiesL2Connector(args.symbol, Path(args.config_dir), Path(args.data_dir))
    conn.run(args.date, args.l2_csv, args.trades_csv)


if __name__ == "__main__":
    main()
