"""Forex L1-only historical tick adapter (e.g. Dukascopy CSV -> ZSTD Parquet)."""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from base import MarketConnector


class ForexL1Connector(MarketConnector):
    """
    Converts L1 tick CSV (ts_exchange_ns,bid,ask,bid_vol,ask_vol) into L1-only l2_book Parquet
    (preserving exact SNAPSHOT_START/END + DELTA_UPDATE contract for L1_ONLY book_capability).
    """

    def run(self, date_str: str, csv_path: Path) -> None:
        df = pl.read_csv(csv_path)
        l2_rows: list[tuple] = []
        seq = 1
        prev_bid = None
        prev_ask = None

        for idx, r in enumerate(df.iter_rows(named=True)):
            ts_ex = int(r["ts_exchange_ns"])
            ts_loc = int(r.get("ts_local_ns", ts_ex))
            bid_p = self.to_price_raw(r["bid"])
            ask_p = self.to_price_raw(r["ask"])
            bid_q = max(1, self.to_qty_raw(r.get("bid_vol", 1.0)))
            ask_q = max(1, self.to_qty_raw(r.get("ask_vol", 1.0)))

            if idx == 0:
                l2_rows.append((ts_ex, ts_loc, self.symbol, 0, 0, bid_p, bid_q, seq))
                l2_rows.append((ts_ex, ts_loc, self.symbol, 2, 1, ask_p, ask_q, seq))
            else:
                if prev_bid is not None and prev_bid != bid_p:
                    seq += 1
                    l2_rows.append((ts_ex, ts_loc, self.symbol, 3, 0, prev_bid, 0, seq))
                seq += 1
                l2_rows.append((ts_ex, ts_loc, self.symbol, 3, 0, bid_p, bid_q, seq))

                if prev_ask is not None and prev_ask != ask_p:
                    seq += 1
                    l2_rows.append((ts_ex, ts_loc, self.symbol, 3, 1, prev_ask, 0, seq))
                seq += 1
                l2_rows.append((ts_ex, ts_loc, self.symbol, 3, 1, ask_p, ask_q, seq))

            prev_bid = bid_p
            prev_ask = ask_p

        out_l2 = self.write_l2_batch(l2_rows, date_str, 0)
        # Empty trades file with valid schema so StreamMerger finds both partitions cleanly
        out_tr = self.write_trades_batch([], date_str, 0)
        print(f"[forex_l1] Wrote {len(l2_rows)} L1 events -> {out_l2} (empty trades -> {out_tr})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forex L1-only CSV -> Parquet adapter")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--date", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    args = parser.parse_args()

    conn = ForexL1Connector(args.symbol, Path(args.config_dir), Path(args.data_dir))
    conn.run(args.date, args.csv)


if __name__ == "__main__":
    main()
