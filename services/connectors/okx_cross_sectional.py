#!/usr/bin/env python3
"""
OKX Expanded 28-Perpetual Cross-Sectional Collector (1Dutc Candles + 8H Funding -> Parquet ZSTD).

Collects 28 liquid crypto *-USDT-SWAP perpetuals on OKX from 2021-11-01 to 2026-12-23:
  - Candles 1Dutc: data/raw/cs_candles_1d/symbol=<INST>/candles_1d.parquet
  - Funding 8H:    data/raw/cs_funding_8h/symbol=<INST>/funding_8h.parquet (OKX REST + Binance Vision historical backfill)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import polars as pl

from okx_candles_4h import fetch_funding_8h, okx_get_json

CROSS_SECTIONAL_UNIVERSE = [
    # 8 original basket
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "BNB-USDT-SWAP",
    "XRP-USDT-SWAP",
    "LINK-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "DOGE-USDT-SWAP",
    # 20 liquid crypto majors/alts with multi-year history
    "ADA-USDT-SWAP",
    "LTC-USDT-SWAP",
    "DOT-USDT-SWAP",
    "UNI-USDT-SWAP",
    "ATOM-USDT-SWAP",
    "NEAR-USDT-SWAP",
    "FIL-USDT-SWAP",
    "BCH-USDT-SWAP",
    "ETC-USDT-SWAP",
    "AAVE-USDT-SWAP",
    "TRX-USDT-SWAP",
    "SHIB-USDT-SWAP",
    "APT-USDT-SWAP",
    "ARB-USDT-SWAP",
    "OP-USDT-SWAP",
    "SUI-USDT-SWAP",
    "XLM-USDT-SWAP",
    "ZEC-USDT-SWAP",
    "LDO-USDT-SWAP",
    "PEPE-USDT-SWAP",
]

DAY_NS = 24 * 3600 * 1_000_000_000


def fetch_candles_1d(inst_id: str, start_ms: int, end_exclusive_ms: int, sleep_s: float = 0.12) -> pl.DataFrame:
    rows: List[Tuple[int, int, float, float, float, float, float, float]] = []
    cursor_after = end_exclusive_ms

    while True:
        data = okx_get_json(
            "/api/v5/market/history-candles",
            {"instId": inst_id, "bar": "1Dutc", "limit": "100", "after": str(cursor_after)},
        )
        if not data:
            break

        oldest_ts = None
        for r in data:
            ts_open_ms = int(r[0])
            if oldest_ts is None or ts_open_ms < oldest_ts:
                oldest_ts = ts_open_ms
            if str(r[8]) != "1":
                continue
            if ts_open_ms < start_ms or ts_open_ms >= end_exclusive_ms:
                continue
            ts_open_ns = ts_open_ms * 1_000_000
            rows.append(
                (
                    ts_open_ns,
                    ts_open_ns + DAY_NS,
                    float(r[1]),  # open
                    float(r[2]),  # high
                    float(r[3]),  # low
                    float(r[4]),  # close
                    float(r[6]),  # vol_base
                    float(r[7]),  # vol_quote (USDT)
                )
            )

        if oldest_ts is None or oldest_ts <= start_ms or oldest_ts >= cursor_after:
            break
        cursor_after = oldest_ts
        time.sleep(sleep_s)

    schema = {
        "ts_open_ns": pl.Int64,
        "ts_close_ns": pl.Int64,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "vol_base": pl.Float64,
        "vol_quote": pl.Float64,
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema, orient="row").unique(subset=["ts_open_ns"], keep="last").sort("ts_open_ns")


def collect_asset(inst_id: str, start_ms: int, end_excl_ms: int, data_dir: Path, force: bool = False) -> Dict[str, Any]:
    c_dir = data_dir / "raw" / "cs_candles_1d" / f"symbol={inst_id}"
    c_file = c_dir / "candles_1d.parquet"
    f_dir = data_dir / "raw" / "cs_funding_8h" / f"symbol={inst_id}"
    f_file = f_dir / "funding_8h.parquet"

    if c_file.exists() and not force:
        cdf = pl.read_parquet(c_file)
    else:
        cdf = fetch_candles_1d(inst_id, start_ms, end_excl_ms)
        c_dir.mkdir(parents=True, exist_ok=True)
        tmp = c_file.with_suffix(".parquet.tmp")
        cdf.write_parquet(tmp, compression="zstd")
        os.replace(tmp, c_file)

    # Reuse existing funding_8h cache if already collected for the 8 core assets
    existing_f = data_dir / "raw" / "funding_8h" / f"symbol={inst_id}" / "funding_8h.parquet"
    if f_file.exists() and not force:
        fdf = pl.read_parquet(f_file)
    elif existing_f.exists() and not force:
        fdf = pl.read_parquet(existing_f)
        f_dir.mkdir(parents=True, exist_ok=True)
        tmp = f_file.with_suffix(".parquet.tmp")
        fdf.write_parquet(tmp, compression="zstd")
        os.replace(tmp, f_file)
    else:
        fdf = fetch_funding_8h(inst_id, start_ms, end_excl_ms)
        f_dir.mkdir(parents=True, exist_ok=True)
        tmp = f_file.with_suffix(".parquet.tmp")
        fdf.write_parquet(tmp, compression="zstd")
        os.replace(tmp, f_file)

    first_d = dt.datetime.fromtimestamp(int(cdf["ts_open_ns"][0]) / 1e9, tz=dt.timezone.utc).strftime("%Y-%m-%d") if cdf.height > 0 else "N/A"
    last_d = dt.datetime.fromtimestamp(int(cdf["ts_open_ns"][-1]) / 1e9, tz=dt.timezone.utc).strftime("%Y-%m-%d") if cdf.height > 0 else "N/A"
    print(f"[cs_1d] {inst_id:16s}: days={cdf.height:4d}, funding_8h={fdf.height:4d}, range=[{first_d} .. {last_d}]", flush=True)
    return {"symbol": inst_id, "days": cdf.height, "funding_8h": fdf.height, "first_date": first_d, "last_date": last_d}


def main() -> int:
    parser = argparse.ArgumentParser(description="OKX 28-Perpetual 1D + 8H Funding Collector for Cross-Sectional L/S")
    parser.add_argument("--symbols", default=",".join(CROSS_SECTIONAL_UNIVERSE))
    parser.add_argument("--start-date", default="2021-11-01")
    parser.add_argument("--end-date", default="2026-12-23")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    start_ms = int(dt.datetime(d0.year, d0.month, d0.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_excl_ms = int((dt.datetime(d1.year, d1.month, d1.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1000)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    data_dir = Path(args.data_dir)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(collect_asset, sym, start_ms, end_excl_ms, data_dir, args.force) for sym in symbols]
        results = [f.result() for f in futs]

    print(f"[cs_1d] DONE: {len(results)} perpetuals collected for {d0}..{d1}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
