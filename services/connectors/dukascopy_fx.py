#!/usr/bin/env python3
"""
Dukascopy Public Historical L1 Tick Connector (EURUSD real Bid/Ask -> Parquet ZSTD).

Downloads hourly LZMA-compressed .bi5 tick files from Dukascopy's public datafeed:
  https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YEAR}/{MONTH_0IDX:02d}/{DAY:02d}/{HOUR:02d}h_ticks.bi5

Each 20-byte big-endian record (>IIIff):
  - ms_offset (uint32): milliseconds from start of UTC hour
  - ask_int   (uint32): ask price * 10^5 (direct Int64 for EURUSD price_scale=100_000, zero float!)
  - bid_int   (uint32): bid price * 10^5 (direct Int64 for EURUSD price_scale=100_000, zero float!)
  - ask_vol   (float32): ask volume in millions of base currency
  - bid_vol   (float32): bid volume in millions of base currency

Output Parquet schema (data/raw/l1_quotes/symbol=EURUSD/date=YYYY-MM-DD/part-000.parquet, ZSTD):
  ts_exchange_ns : Int64
  bid_raw        : Int64
  ask_raw        : Int64
  bid_qty_raw    : Int64  (micro-lots * qty_scale=100)
  ask_qty_raw    : Int64  (micro-lots * qty_scale=100)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import lzma
import os
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple

import polars as pl

RECORD_FMT = ">IIIff"
RECORD_SIZE = struct.calcsize(RECORD_FMT)  # 20 bytes
DUKASCOPY_BASE = "https://datafeed.dukascopy.com/datafeed"


def decode_bi5_hour(raw_bytes: bytes, hour_epoch_ms: int) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
    if not raw_bytes:
        return [], [], [], [], []
    data = lzma.decompress(raw_bytes)
    n_rec = len(data) // RECORD_SIZE
    if n_rec == 0:
        return [], [], [], [], []

    ts_list: List[int] = []
    bid_list: List[int] = []
    ask_list: List[int] = []
    bid_qty_list: List[int] = []
    ask_qty_list: List[int] = []

    for ms_off, ask_int, bid_int, ask_vol_m, bid_vol_m in struct.iter_unpack(RECORD_FMT, data[: n_rec * RECORD_SIZE]):
        if bid_int <= 0 or ask_int <= 0 or ask_int < bid_int:
            continue
        ts_ns = (hour_epoch_ms + ms_off) * 1_000_000
        # 1 million base units = 1,000 micro-lots; qty_scale = 100 (100 = 1 micro-lot)
        bid_qty = max(100, int(round(bid_vol_m * 100_000.0)))
        ask_qty = max(100, int(round(ask_vol_m * 100_000.0)))
        ts_list.append(ts_ns)
        bid_list.append(int(bid_int))
        ask_list.append(int(ask_int))
        bid_qty_list.append(bid_qty)
        ask_qty_list.append(ask_qty)

    return ts_list, bid_list, ask_list, bid_qty_list, ask_qty_list


def fetch_hour_bytes(symbol: str, day: dt.date, hour: int, retries: int = 3) -> bytes:
    # Dukascopy months are 0-indexed (00=Jan .. 11=Dec)
    url = f"{DUKASCOPY_BASE}/{symbol}/{day.year}/{day.month - 1:02d}/{day.day:02d}/{hour:02d}h_ticks.bi5"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-matching-lab/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                if resp.status == 200:
                    return resp.read()
                return b""
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            return b""
        except Exception:
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
            else:
                raise
    return b""


def download_day(symbol: str, day: dt.date, data_dir: Path, force: bool = False, workers: int = 8) -> Tuple[str, int, str]:
    out_dir = data_dir / "raw" / "l1_quotes" / f"symbol={symbol}" / f"date={day.isoformat()}"
    out_file = out_dir / "part-000.parquet"
    if out_file.exists() and not force:
        return (day.isoformat(), -1, "cached")

    # Skip Saturdays (FX market closed all day Saturday UTC)
    if day.weekday() == 5:
        return (day.isoformat(), 0, "saturday")

    all_ts: List[int] = []
    all_bid: List[int] = []
    all_ask: List[int] = []
    all_bqty: List[int] = []
    all_aqty: List[int] = []

    def _work(hr: int):
        raw = fetch_hour_bytes(symbol, day, hr)
        hr_epoch_ms = int(dt.datetime(day.year, day.month, day.day, hr, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
        return hr, decode_bi5_hour(raw, hr_epoch_ms)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_work, range(24)))

    results.sort(key=lambda x: x[0])
    for _, (ts_l, bid_l, ask_l, bq_l, aq_l) in results:
        if ts_l:
            all_ts.extend(ts_l)
            all_bid.extend(bid_l)
            all_ask.extend(ask_l)
            all_bqty.extend(bq_l)
            all_aqty.extend(aq_l)

    if not all_ts:
        return (day.isoformat(), 0, "empty")

    df = pl.DataFrame(
        {
            "ts_exchange_ns": pl.Series(all_ts, dtype=pl.Int64),
            "bid_raw": pl.Series(all_bid, dtype=pl.Int64),
            "ask_raw": pl.Series(all_ask, dtype=pl.Int64),
            "bid_qty_raw": pl.Series(all_bqty, dtype=pl.Int64),
            "ask_qty_raw": pl.Series(all_aqty, dtype=pl.Int64),
        }
    ).sort("ts_exchange_ns")

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_file, compression="zstd")
    os.replace(tmp_file, out_file)
    return (day.isoformat(), df.height, "ok")


def download_exness_months(
    symbol: str,
    start_date: dt.date,
    end_date: dt.date,
    data_dir: Path,
    feed_symbol: str = "EURUSD_Raw_Spread",
    force: bool = False,
) -> None:
    """
    Downloads real tick-by-tick ECN Raw Spread Bid/Ask monthly ZIP archives from Exness public archive
    (https://ticks.ex2archive.com/ticks/{feed_symbol}/{YYYY}/{MM}/Exness_{feed_symbol}_{YYYY}_{MM}.zip)
    and writes daily Hive-partitioned ZSTD Parquet files with the exact L1 schema.
    """
    import io
    import zipfile

    months: List[Tuple[int, int]] = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1

    total_ticks = 0
    saved_days = 0
    cached_days = 0

    for year, month in months:
        url = f"https://ticks.ex2archive.com/ticks/{feed_symbol}/{year:04d}/{month:02d}/Exness_{feed_symbol}_{year:04d}_{month:02d}.zip"
        print(f"[fx_l1:exness] Downloading {url} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "quant-matching-lab/1.0"})
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            zbytes = resp.read()

        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as cf:
                df = pl.read_csv(
                    cf.read(),
                    columns=["Timestamp", "Bid", "Ask"],
                    schema_overrides={"Timestamp": pl.Utf8, "Bid": pl.Float64, "Ask": pl.Float64},
                )

        # Parse ISO UTC timestamp -> Int64 nanoseconds and scale Bid/Ask * 100_000 -> Int64
        df = (
            df.with_columns(
                pl.col("Timestamp")
                .str.to_datetime("%Y-%m-%d %H:%M:%S%.f%#z", time_zone="UTC")
                .dt.epoch("ns")
                .cast(pl.Int64)
                .alias("ts_exchange_ns"),
                (pl.col("Bid") * 100_000.0).round(0).cast(pl.Int64).alias("bid_raw"),
                (pl.col("Ask") * 100_000.0).round(0).cast(pl.Int64).alias("ask_raw"),
                pl.lit(100, dtype=pl.Int64).alias("bid_qty_raw"),
                pl.lit(100, dtype=pl.Int64).alias("ask_qty_raw"),
                pl.col("Timestamp").str.slice(0, 10).alias("_date"),
            )
            .filter((pl.col("bid_raw") > 0) & (pl.col("ask_raw") >= pl.col("bid_raw")))
            .select(["_date", "ts_exchange_ns", "bid_raw", "ask_raw", "bid_qty_raw", "ask_qty_raw"])
            .sort("ts_exchange_ns")
        )

        for (d_str,), part in df.group_by("_date", maintain_order=True):
            d_obj = dt.date.fromisoformat(d_str)
            if d_obj < start_date or d_obj > end_date:
                continue
            out_dir = data_dir / "raw" / "l1_quotes" / f"symbol={symbol}" / f"date={d_str}"
            out_file = out_dir / "part-000.parquet"
            if out_file.exists() and not force:
                cached_days += 1
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = out_file.with_suffix(".parquet.tmp")
            part.drop("_date").write_parquet(tmp_file, compression="zstd")
            os.replace(tmp_file, out_file)
            saved_days += 1
            total_ticks += part.height

    print(
        f"[fx_l1:exness] DONE {symbol} {start_date}..{end_date}: "
        f"saved={saved_days} days ({total_ticks:,} real L1 quotes), cached={cached_days} days"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="FX Real L1 Bid/Ask Tick Downloader (Dukascopy .bi5 / Exness Raw Spread) -> Parquet ZSTD")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--source", choices=["dukascopy", "exness_raw"], default="exness_raw")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD inclusive")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD inclusive")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    data_dir = Path(args.data_dir)

    if args.source == "exness_raw":
        feed_sym = f"{args.symbol}_Raw_Spread"
        download_exness_months(args.symbol, d0, d1, data_dir, feed_symbol=feed_sym, force=args.force)
        return 0

    days: List[dt.date] = []
    cur = d0
    while cur <= d1:
        days.append(cur)
        cur += dt.timedelta(days=1)

    total_ticks = 0
    ok_days = 0
    cached_days = 0
    empty_days = 0
    for day in days:
        d_str, count, status = download_day(args.symbol, day, data_dir, force=args.force, workers=args.workers)
        if status == "ok":
            ok_days += 1
            total_ticks += count
            print(f"[dukascopy_fx] {args.symbol} {d_str}: {count:,} L1 quotes saved (ZSTD)", flush=True)
        elif status == "cached":
            cached_days += 1
        else:
            empty_days += 1

    print(
        f"[dukascopy_fx] DONE {args.symbol} {args.start_date}..{args.end_date}: "
        f"downloaded={ok_days} ({total_ticks:,} quotes), cached={cached_days}, empty/weekend={empty_days}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
