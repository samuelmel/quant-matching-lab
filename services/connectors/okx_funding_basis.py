#!/usr/bin/env python3
"""
OKX Spot + Perp + 8H Funding Rate Aligned Basis Collector (Parquet ZSTD).

Collects for the 8-asset universe (BTC, ETH, SOL, BNB, XRP, LINK, AVAX, DOGE):
  - OKX Spot 4H candles (<COIN>-USDT) -> data/raw/spot_4h/symbol=<COIN>-USDT/candles_4h.parquet
  - Reuses OKX Perp 4H candles (<COIN>-USDT-SWAP) from data/raw/candles_4h/
  - Completes 8H Funding Rate history (<COIN>-USDT-SWAP) in data/raw/funding_8h/
  - Aligns Spot close, Perp close, real Basis = (perp - spot) / spot, and Funding Rate
    strictly on 8H UTC settlement timestamps (00:00, 08:00, 16:00 UTC):
      data/raw/funding_basis_8h/symbol=<COIN>-USDT-SWAP/basis_8h.parquet
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import os
from pathlib import Path
from typing import Any, Dict, List

import polars as pl

from okx_candles_4h import (
    DEFAULT_BASKET,
    FOUR_HOURS_NS,
    fetch_candles_4h,
    fetch_funding_8h,
)

EIGHT_HOURS_NS = 8 * 3600 * 1_000_000_000


def collect_basis_for_symbol(
    perp_sym: str,
    start_ms: int,
    end_exclusive_ms: int,
    data_dir: Path,
    force_spot: bool = False,
    force_funding: bool = False,
) -> Dict[str, Any]:
    spot_sym = perp_sym.replace("-SWAP", "")

    # 1. Spot 4H candles (OKX REST, cached)
    spot_dir = data_dir / "raw" / "spot_4h" / f"symbol={spot_sym}"
    spot_file = spot_dir / "candles_4h.parquet"
    if spot_file.exists() and not force_spot:
        spot_df = pl.read_parquet(spot_file)
    else:
        spot_df = fetch_candles_4h(spot_sym, start_ms, end_exclusive_ms)
        spot_dir.mkdir(parents=True, exist_ok=True)
        tmp = spot_file.with_suffix(".parquet.tmp")
        spot_df.write_parquet(tmp, compression="zstd")
        os.replace(tmp, spot_file)

    # 2. Perp 4H candles (reuse existing cache)
    perp_file = data_dir / "raw" / "candles_4h" / f"symbol={perp_sym}" / "candles_4h.parquet"
    if not perp_file.exists():
        perp_df = fetch_candles_4h(perp_sym, start_ms, end_exclusive_ms)
        perp_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = perp_file.with_suffix(".parquet.tmp")
        perp_df.write_parquet(tmp, compression="zstd")
        os.replace(tmp, perp_file)
    else:
        perp_df = pl.read_parquet(perp_file)

    # 3. 8H Funding Rate history (extend to cover up to end_exclusive_ms if needed)
    fund_file = data_dir / "raw" / "funding_8h" / f"symbol={perp_sym}" / "funding_8h.parquet"
    need_fund = force_funding or (not fund_file.exists())
    old_fund = pl.read_parquet(fund_file) if fund_file.exists() else None
    if old_fund is not None and not force_funding:
        max_f_ns = int(old_fund["ts_funding_ns"].max()) if old_fund.height > 0 else 0
        if max_f_ns < (end_exclusive_ms * 1_000_000 - EIGHT_HOURS_NS * 3):
            # Fetch only missing tail starting from max_f_ns
            tail_start_ms = max(start_ms, max_f_ns // 1_000_000)
            tail_df = fetch_funding_8h(perp_sym, tail_start_ms, end_exclusive_ms)
            fund_df = (
                pl.concat([old_fund, tail_df], how="vertical")
                .unique(subset=["ts_funding_ns"], keep="last")
                .sort("ts_funding_ns")
            )
            tmp = fund_file.with_suffix(".parquet.tmp")
            fund_df.write_parquet(tmp, compression="zstd")
            os.replace(tmp, fund_file)
        else:
            fund_df = old_fund
    else:
        fund_df = fetch_funding_8h(perp_sym, start_ms, end_exclusive_ms)
        fund_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = fund_file.with_suffix(".parquet.tmp")
        fund_df.write_parquet(tmp, compression="zstd")
        os.replace(tmp, fund_file)

    # 4. Align Spot close, Perp close, and Funding Rate on exact 8H settlement timestamps (00:00, 08:00, 16:00 UTC)
    # A 4H candle with ts_close_ns divisible by 8H closes exactly at 00:00, 08:00, or 16:00 UTC.
    spot_8h = (
        spot_df.filter((pl.col("ts_close_ns") % EIGHT_HOURS_NS) == 0)
        .select(
            pl.col("ts_close_ns").alias("ts_ns"),
            pl.col("close").alias("spot_price"),
            pl.col("vol_quote").alias("spot_vol_4h"),
        )
        .unique(subset=["ts_ns"], keep="last")
    )
    perp_8h = (
        perp_df.filter((pl.col("ts_close_ns") % EIGHT_HOURS_NS) == 0)
        .select(
            pl.col("ts_close_ns").alias("ts_ns"),
            pl.col("close").alias("perp_price"),
            pl.col("vol_quote").alias("perp_vol_4h"),
        )
        .unique(subset=["ts_ns"], keep="last")
    )
    fund_8h = (
        fund_df.filter((pl.col("ts_funding_ns") % EIGHT_HOURS_NS) == 0)
        .select(
            pl.col("ts_funding_ns").alias("ts_ns"),
            pl.col("funding_rate"),
        )
        .unique(subset=["ts_ns"], keep="last")
    )

    aligned = (
        spot_8h.join(perp_8h, on="ts_ns", how="inner")
        .join(fund_8h, on="ts_ns", how="inner")
        .filter((pl.col("spot_price") > 0.0) & (pl.col("perp_price") > 0.0))
        .with_columns(
            ((pl.col("perp_price") - pl.col("spot_price")) / pl.col("spot_price")).alias("basis"),
            (pl.col("perp_vol_4h") * 2.0).alias("vol_quote_8h"),
        )
        .select(["ts_ns", "spot_price", "perp_price", "basis", "funding_rate", "vol_quote_8h"])
        .sort("ts_ns")
    )

    out_dir = data_dir / "raw" / "funding_basis_8h" / f"symbol={perp_sym}"
    out_file = out_dir / "basis_8h.parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".parquet.tmp")
    aligned.write_parquet(tmp, compression="zstd")
    os.replace(tmp, out_file)

    ts_list = aligned["ts_ns"].to_list()
    n = len(ts_list)
    assert all(ts_list[i] < ts_list[i + 1] for i in range(n - 1)), f"{perp_sym}: non-monotonic basis_8h!"
    gaps = sum(1 for i in range(n - 1) if (ts_list[i + 1] - ts_list[i]) != EIGHT_HOURS_NS)
    first_dt = dt.datetime.fromtimestamp(ts_list[0] / 1e9, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M") if n > 0 else "N/A"
    last_dt = dt.datetime.fromtimestamp(ts_list[-1] / 1e9, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M") if n > 0 else "N/A"
    mean_basis_bps = float(aligned["basis"].mean() * 10_000.0) if n > 0 else 0.0
    mean_ann_fund_pct = float(aligned["funding_rate"].mean() * 3.0 * 365.0 * 100.0) if n > 0 else 0.0

    info = {
        "symbol": perp_sym,
        "rows_8h": n,
        "gaps_8h": gaps,
        "first_utc": first_dt,
        "last_utc": last_dt,
        "mean_basis_bps": round(mean_basis_bps, 2),
        "mean_ann_funding_pct": round(mean_ann_fund_pct, 2),
    }
    print(
        f"[basis_8h] {perp_sym:15s}: rows={n:4d}, gaps={gaps:2d}, range=[{first_dt} .. {last_dt}], "
        f"mean_basis={mean_basis_bps:+.2f}bps, mean_ann_fund={mean_ann_fund_pct:+.2f}%",
        flush=True,
    )
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="OKX Spot + Perp + 8H Funding Basis Collector (Parquet ZSTD)")
    parser.add_argument("--symbols", default=",".join(DEFAULT_BASKET))
    parser.add_argument("--start-date", default="2021-12-01")
    parser.add_argument("--end-date", default="2026-12-23")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force-spot", action="store_true")
    parser.add_argument("--force-funding", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    start_ms = int(dt.datetime(d0.year, d0.month, d0.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_excl_ms = int((dt.datetime(d1.year, d1.month, d1.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1000)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    data_dir = Path(args.data_dir)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(collect_basis_for_symbol, sym, start_ms, end_excl_ms, data_dir, args.force_spot, args.force_funding)
            for sym in symbols
        ]
        results = [f.result() for f in futs]

    print(f"[basis_8h] DONE: {len(results)} symbols aligned for {d0}..{d1}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
