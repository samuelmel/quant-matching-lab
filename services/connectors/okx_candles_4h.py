#!/usr/bin/env python3
"""
OKX Public REST Collector: 4H Candles + 8H Funding Rate History -> Apache Parquet (ZSTD).

Endpoints:
  - /api/v5/market/history-candles?instId=<INST>&bar=4H&limit=100&after=<ts_ms>
  - /api/v5/public/funding-rate-history?instId=<INST>&limit=100&after=<ts_ms>

Strict OOS Guard:
  Refuses end_date >= 2025-07-01 unless --unlock-oos is explicitly passed.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import polars as pl

DEFAULT_BASKET = [
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "BNB-USDT-SWAP",
    "XRP-USDT-SWAP",
    "LINK-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "DOGE-USDT-SWAP",
]

OKX_BASE = "https://www.okx.com"
OOS_LOCK_DATE = dt.date(2025, 7, 1)
FOUR_HOURS_MS = 4 * 3600 * 1000
FOUR_HOURS_NS = FOUR_HOURS_MS * 1_000_000


def okx_get_json(path: str, params: Dict[str, str], retries: int = 5) -> List[Any]:
    qs = urllib.parse.urlencode(params)
    url = f"{OKX_BASE}{path}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-matching-lab/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                code = str(payload.get("code", ""))
                if code == "0":
                    return payload.get("data", []) or []
                if code in ("50011", "50013", "50001"):  # rate limit / busy
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                raise RuntimeError(f"OKX API error code={code} msg={payload.get('msg')} url={url}")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
        except Exception:
            if attempt + 1 < retries:
                time.sleep(0.5 * (2 ** attempt))
            else:
                raise
    return []


def fetch_candles_4h(inst_id: str, start_ms: int, end_exclusive_ms: int, sleep_s: float = 0.12) -> pl.DataFrame:
    rows: List[Tuple[int, int, float, float, float, float, float, float]] = []
    cursor_after = end_exclusive_ms

    while True:
        data = okx_get_json(
            "/api/v5/market/history-candles",
            {"instId": inst_id, "bar": "4H", "limit": "100", "after": str(cursor_after)},
        )
        if not data:
            break

        oldest_ts = None
        for r in data:
            ts_open_ms = int(r[0])
            if oldest_ts is None or ts_open_ms < oldest_ts:
                oldest_ts = ts_open_ms
            # Only confirmed (closed) candles strictly within [start_ms, end_exclusive_ms)
            if str(r[8]) != "1":
                continue
            if ts_open_ms < start_ms or ts_open_ms >= end_exclusive_ms:
                continue
            ts_open_ns = ts_open_ms * 1_000_000
            ts_close_ns = ts_open_ns + FOUR_HOURS_NS
            rows.append(
                (
                    ts_open_ns,
                    ts_close_ns,
                    float(r[1]),  # open
                    float(r[2]),  # high
                    float(r[3]),  # low
                    float(r[4]),  # close
                    float(r[6]),  # vol_base (volCcy)
                    float(r[7]),  # vol_quote (volCcyQuote)
                )
            )

        if oldest_ts is None or oldest_ts <= start_ms or oldest_ts >= cursor_after:
            break
        cursor_after = oldest_ts
        time.sleep(sleep_s)

    if not rows:
        return pl.DataFrame(
            schema={
                "ts_open_ns": pl.Int64,
                "ts_close_ns": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "vol_base": pl.Float64,
                "vol_quote": pl.Float64,
            }
        )

    df = (
        pl.DataFrame(
            rows,
            schema={
                "ts_open_ns": pl.Int64,
                "ts_close_ns": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "vol_base": pl.Float64,
                "vol_quote": pl.Float64,
            },
            orient="row",
        )
        .unique(subset=["ts_open_ns"], keep="last")
        .sort("ts_open_ns")
    )
    return df


def fetch_funding_8h(inst_id: str, start_ms: int, end_exclusive_ms: int, sleep_s: float = 0.12) -> pl.DataFrame:
    import io
    import zipfile

    rows: List[Tuple[int, float]] = []
    cursor_after = end_exclusive_ms

    # 1. Try OKX REST public funding-rate-history first (covers recent ~3 months)
    while True:
        data = okx_get_json(
            "/api/v5/public/funding-rate-history",
            {"instId": inst_id, "limit": "100", "after": str(cursor_after)},
        )
        if not data:
            break

        oldest_ts = None
        for r in data:
            ts_ms = int(r["fundingTime"])
            if oldest_ts is None or ts_ms < oldest_ts:
                oldest_ts = ts_ms
            if ts_ms < start_ms or ts_ms >= end_exclusive_ms:
                continue
            rate_str = r.get("realizedRate") or r.get("fundingRate") or "0"
            # Snap to exact UTC hour (ms jitter of a few ms)
            snapped_ns = int(round(ts_ms / 3_600_000.0)) * 3_600_000 * 1_000_000
            rows.append((snapped_ns, float(rate_str)))

        if oldest_ts is None or oldest_ts <= start_ms or oldest_ts >= cursor_after:
            break
        cursor_after = oldest_ts
        time.sleep(sleep_s)

    # 2. If OKX REST left a gap after start_ms (due to ~3-month REST retention), backfill missing range from Binance Vision
    min_okx_ms = (min(r[0] for r in rows) // 1_000_000) if rows else end_exclusive_ms
    if min_okx_ms > start_ms + 24 * 3600 * 1000:
        b_sym = inst_id.replace("-USDT-SWAP", "USDT")
        b_sym = {"SHIBUSDT": "1000SHIBUSDT", "PEPEUSDT": "1000PEPEUSDT"}.get(b_sym, b_sym)
        d0 = dt.datetime.fromtimestamp(start_ms / 1000.0, tz=dt.timezone.utc).date()
        d1 = dt.datetime.fromtimestamp((min_okx_ms - 1) / 1000.0, tz=dt.timezone.utc).date()
        y, m = d0.year, d0.month
        while (y, m) <= (d1.year, d1.month):
            url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{b_sym}/{b_sym}-fundingRate-{y:04d}-{m:02d}.zip"
            req = urllib.request.Request(url, headers={"User-Agent": "quant-matching-lab/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    zbytes = resp.read()
                with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                    csv_name = zf.namelist()[0]
                    with zf.open(csv_name) as cf:
                        lines = cf.read().decode("utf-8").splitlines()
                for line in lines[1:]:
                    parts = line.split(",")
                    if len(parts) < 3:
                        continue
                    ts_ms = int(parts[0])
                    if ts_ms < start_ms or ts_ms >= end_exclusive_ms:
                        continue
                    snapped_ns = int(round(ts_ms / 3_600_000.0)) * 3_600_000 * 1_000_000
                    rows.append((snapped_ns, float(parts[2])))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
            m += 1
            if m > 12:
                m = 1
                y += 1

    if not rows:
        return pl.DataFrame(schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64})

    df = (
        pl.DataFrame(
            rows,
            schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64},
            orient="row",
        )
        .unique(subset=["ts_funding_ns"], keep="last")
        .sort("ts_funding_ns")
    )
    return df


def validate_and_report_symbol(inst_id: str, candles_df: pl.DataFrame, funding_df: pl.DataFrame, start_ms: int) -> Dict[str, Any]:
    n_c = candles_df.height
    n_f = funding_df.height
    if n_c == 0:
        return {"symbol": inst_id, "candles": 0, "funding": n_f, "gaps": 0, "first_utc": None, "last_utc": None}

    ts_arr = candles_df["ts_open_ns"].to_list()
    assert all(ts_arr[i] < ts_arr[i + 1] for i in range(n_c - 1)), f"{inst_id}: non-monotonic candles!"
    gaps = sum(1 for i in range(n_c - 1) if (ts_arr[i + 1] - ts_arr[i]) != FOUR_HOURS_NS)

    first_dt = dt.datetime.fromtimestamp(ts_arr[0] / 1e9, tz=dt.timezone.utc)
    last_dt = dt.datetime.fromtimestamp(ts_arr[-1] / 1e9, tz=dt.timezone.utc)
    listed_late = ts_arr[0] > (start_ms * 1_000_000 + FOUR_HOURS_NS)

    if n_f > 1:
        fts = funding_df["ts_funding_ns"].to_list()
        assert all(fts[i] < fts[i + 1] for i in range(n_f - 1)), f"{inst_id}: non-monotonic funding!"

    return {
        "symbol": inst_id,
        "candles": n_c,
        "funding": n_f,
        "gaps_4h": gaps,
        "first_utc": first_dt.strftime("%Y-%m-%d %H:%M"),
        "last_utc": last_dt.strftime("%Y-%m-%d %H:%M"),
        "listed_after_start": listed_late,
    }


def collect_symbol(
    inst_id: str,
    start_ms: int,
    end_exclusive_ms: int,
    data_dir: Path,
    force: bool = False,
    force_funding: bool = False,
    append_candles_only: bool = False,
) -> Dict[str, Any]:
    c_dir = data_dir / "raw" / "candles_4h" / f"symbol={inst_id}"
    c_file = c_dir / "candles_4h.parquet"
    f_dir = data_dir / "raw" / "funding_8h" / f"symbol={inst_id}"
    f_file = f_dir / "funding_8h.parquet"

    if append_candles_only:
        new_df = fetch_candles_4h(inst_id, start_ms, end_exclusive_ms)
        if c_file.exists():
            old_df = pl.read_parquet(c_file)
            candles_df = pl.concat([old_df, new_df], how="vertical").unique(subset=["ts_open_ns"], keep="last").sort("ts_open_ns")
        else:
            candles_df = new_df
        c_dir.mkdir(parents=True, exist_ok=True)
        tmp = c_file.with_suffix(".parquet.tmp")
        candles_df.write_parquet(tmp, compression="zstd")
        os.replace(tmp, c_file)
        funding_df = pl.read_parquet(f_file) if f_file.exists() else pl.DataFrame(schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64})
    else:
        if c_file.exists() and not force:
            candles_df = pl.read_parquet(c_file)
        else:
            candles_df = fetch_candles_4h(inst_id, start_ms, end_exclusive_ms)
            c_dir.mkdir(parents=True, exist_ok=True)
            tmp = c_file.with_suffix(".parquet.tmp")
            candles_df.write_parquet(tmp, compression="zstd")
            os.replace(tmp, c_file)

        if f_file.exists() and not force and not force_funding:
            funding_df = pl.read_parquet(f_file)
        else:
            funding_df = fetch_funding_8h(inst_id, start_ms, end_exclusive_ms)
            f_dir.mkdir(parents=True, exist_ok=True)
            tmp = f_file.with_suffix(".parquet.tmp")
            funding_df.write_parquet(tmp, compression="zstd")
            os.replace(tmp, f_file)

    info = validate_and_report_symbol(inst_id, candles_df, funding_df, start_ms)
    print(
        f"[okx_4h] {inst_id:15s}: candles={info['candles']:5d}, funding={info['funding']:4d}, "
        f"gaps={info['gaps_4h']:2d}, range=[{info['first_utc']} .. {info['last_utc']}]"
        + (" (LISTED_LATE)" if info["listed_after_start"] else ""),
        flush=True,
    )
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="OKX 4H Candles + 8H Funding Rate Collector (Parquet ZSTD)")
    parser.add_argument("--symbols", default=",".join(DEFAULT_BASKET))
    parser.add_argument("--start-date", default="2021-10-01", help="YYYY-MM-DD inclusive")
    parser.add_argument("--end-date", default="2025-06-30", help="YYYY-MM-DD inclusive")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-funding", action="store_true")
    parser.add_argument("--append-candles-only", action="store_true")
    parser.add_argument("--unlock-oos", action="store_true", help="Required to download dates >= 2025-07-01")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    if d1 >= OOS_LOCK_DATE and not args.unlock_oos:
        raise ValueError(
            f"OOS VAULT GUARD: end_date={d1} >= {OOS_LOCK_DATE}. Pass --unlock-oos explicitly only when authorized."
        )

    start_ms = int(dt.datetime(d0.year, d0.month, d0.day, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_excl_dt = dt.datetime(d1.year, d1.month, d1.day, 0, 0, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    end_exclusive_ms = int(end_excl_dt.timestamp() * 1000)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    data_dir = Path(args.data_dir)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                collect_symbol,
                sym,
                start_ms,
                end_exclusive_ms,
                data_dir,
                args.force,
                args.force_funding,
                args.append_candles_only,
            )
            for sym in symbols
        ]
        results = [f.result() for f in futs]

    print(f"[okx_4h] DONE: {len(results)} symbols collected for {d0}..{d1}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
