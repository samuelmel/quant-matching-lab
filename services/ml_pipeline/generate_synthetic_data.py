"""Deterministic synthetic L2 + Trades Parquet generator for end-to-end validation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import yaml


def generate_synthetic(symbol: str, date: str, config_dir: Path, data_dir: Path, n_steps: int = 800) -> None:
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        inst = yaml.safe_load(f)["instruments"][symbol]

    price_scale = int(inst["price_scale"])
    qty_scale = int(inst["qty_scale"])
    tick = int(inst["tick_size_raw"])
    rng = np.random.default_rng(42)

    base_ts = 1_766_534_400_000_000_000  # 2026-12-24T00:00:00Z in ns
    mid_raw = 100_000 * price_scale if symbol.startswith("BTC") else 130_000 * price_scale

    l2_rows = []
    trade_rows = []

    # Initial 10-level snapshot (event_type: 0=START, 1=LEVEL, 2=END)
    seq = 1
    for lvl in range(10):
        ev_t = 0 if lvl == 0 else 1
        l2_rows.append((base_ts, base_ts + 5_000_000, symbol, ev_t, 0, mid_raw - (lvl + 1) * tick, (5 + lvl) * qty_scale, seq))
        l2_rows.append((base_ts, base_ts + 5_000_000, symbol, 2 if lvl == 9 else 1, 1, mid_raw + (lvl + 1) * tick, (5 + lvl) * qty_scale, seq))

    cur_mid = mid_raw
    prev_bids = [mid_raw - (lvl + 1) * tick for lvl in range(10)]
    prev_asks = [mid_raw + (lvl + 1) * tick for lvl in range(10)]
    trade_id = 1

    for step in range(1, n_steps + 1):
        ts = base_ts + step * 350_000_000  # 350ms steps (> 250ms throttle)

        # Create realistic microstructure signal: imbalance predicts next price drift
        regime = 1 if (step // 35) % 2 == 0 else -1
        bid_qty = (14 if regime > 0 else 2) * qty_scale
        ask_qty = (2 if regime > 0 else 14) * qty_scale

        moved = (step % 2 == 0)
        if moved:
            # Clear old top levels before shifting mid so book never crosses
            for p in prev_bids:
                seq += 1
                l2_rows.append((ts, ts + 5_000_000, symbol, 3, 0, p, 0, seq))
            for p in prev_asks:
                seq += 1
                l2_rows.append((ts, ts + 5_000_000, symbol, 3, 1, p, 0, seq))

            cur_mid += regime * tick * int(rng.integers(1500, 4500))
            prev_bids = [cur_mid - (lvl + 1) * tick for lvl in range(5)]
            prev_asks = [cur_mid + (lvl + 1) * tick for lvl in range(5)]

            for lvl, p in enumerate(prev_bids):
                seq += 1
                q = bid_qty if lvl == 0 else (5 + lvl) * qty_scale
                l2_rows.append((ts, ts + 5_000_000, symbol, 3, 0, p, q, seq))
            for lvl, p in enumerate(prev_asks):
                seq += 1
                q = ask_qty if lvl == 0 else (5 + lvl) * qty_scale
                l2_rows.append((ts, ts + 5_000_000, symbol, 3, 1, p, q, seq))
        else:
            seq += 1
            l2_rows.append((ts, ts + 5_000_000, symbol, 3, 0, prev_bids[0], bid_qty, seq))
            seq += 1
            l2_rows.append((ts, ts + 5_000_000, symbol, 3, 1, prev_asks[0], ask_qty, seq))

        best_bid = prev_bids[0]
        best_ask = prev_asks[0]
        agg_side = 0 if regime > 0 else 1
        trade_price = best_ask if agg_side == 0 else best_bid
        trade_rows.append((ts + 10_000_000, ts + 15_000_000, symbol, trade_id, trade_price, 2 * qty_scale, agg_side))
        trade_id += 1

    l2_df = pl.DataFrame(
        l2_rows,
        schema={
            "ts_exchange_ns": pl.Int64,
            "ts_local_ns": pl.Int64,
            "symbol": pl.String,
            "event_type": pl.UInt8,
            "side": pl.UInt8,
            "price_raw": pl.Int64,
            "qty_raw": pl.Int64,
            "sequence_id": pl.UInt64,
        },
        orient="row",
    )

    trades_df = pl.DataFrame(
        trade_rows,
        schema={
            "ts_exchange_ns": pl.Int64,
            "ts_local_ns": pl.Int64,
            "symbol": pl.String,
            "trade_id": pl.UInt64,
            "price_raw": pl.Int64,
            "qty_raw": pl.Int64,
            "aggressor_side": pl.UInt8,
        },
        orient="row",
    )

    l2_dir = data_dir / "raw" / "l2_book" / f"symbol={symbol}" / f"date={date}"
    tr_dir = data_dir / "raw" / "trades" / f"symbol={symbol}" / f"date={date}"
    l2_dir.mkdir(parents=True, exist_ok=True)
    tr_dir.mkdir(parents=True, exist_ok=True)

    l2_df.write_parquet(l2_dir / "part-000.parquet", compression="zstd")
    trades_df.write_parquet(tr_dir / "part-000.parquet", compression="zstd")
    print(f"[synthetic] Wrote {l2_df.height} L2 rows and {trades_df.height} trade rows for {symbol} ({date})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT_PERP")
    parser.add_argument("--date", default="2026-12-24")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    generate_synthetic(args.symbol, args.date, Path(args.config_dir), Path(args.data_dir), args.steps)


if __name__ == "__main__":
    main()
