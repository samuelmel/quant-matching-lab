"""OKX v5 Market Connector (Rota A — 100% Real Trades + Paginated Funding History + Live L2 WS):
  - --mode history: Downloads 100% of real trades from static.okx.com (NO 30k truncation, NO synthetic L1 book!)
    and fetches full paginated 8h Funding Rate history into data/raw/funding/symbol=<SYM>/funding.parquet.
  - --mode ws: Collects real 400-level L2 Order Book + trades via wss://ws.okx.com/ws/v5/public.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import time
import urllib.request
import zipfile
from datetime import date as date_cls, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import websockets

from base import MarketConnector

FUNDING_SCHEMA = {
    "ts_effective_ns": pl.Int64,
    "funding_rate_bps": pl.Float32,
}


def resolve_okx_inst_id(symbol: str) -> str:
    s = symbol.upper()
    if s == "BTCUSDT_PERP":
        return "BTC-USDT-SWAP"
    if s == "ETHUSDT_PERP":
        return "ETH-USDT-SWAP"
    if s == "BTCUSDT_SPOT":
        return "BTC-USDT"
    if s == "ETHUSDT_SPOT":
        return "ETH-USDT"
    if "PERP" in s:
        return f"{s.replace('USDT_PERP', '')}-USDT-SWAP"
    return f"{s.replace('USDT_SPOT', '')}-USDT"


class OkxConnector(MarketConnector):
    WS_PUBLIC_URL = "wss://ws.okx.com/ws/v5/public"
    HIST_TRADES_URL = (
        "https://static.okx.com/cdn/okex/traderecords/trades/daily/"
        "{yyyymmdd}/{inst_id}-trades-{date_str}.zip"
    )
    FUNDING_HIST_URL = "https://www.okx.com/api/v5/public/funding-rate-history?instId={inst_id}&limit=100"

    def __init__(self, symbol: str, inst_id: str, config_dir: Path, data_dir: Path) -> None:
        super().__init__(symbol, config_dir, data_dir)
        self.inst_id = inst_id.upper()

    def _http_get_json(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "QuantMatchingLab/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_paginated_funding_history(self, days: int = 120) -> Path | None:
        """
        Fetches paginated 8h Funding Rate history covering at least `days` days
        (3 settlements/day -> ~360 rows for 120 days) into data/raw/funding/symbol=<SYM>/funding.parquet.
        ts_effective_ns is the official settlement timestamp (zero look-ahead).
        """
        if not self.inst_id.endswith("-SWAP"):
            return None

        target_records = max(100, days * 3 + 60)
        seen: dict[int, float] = {}
        after_ms: int | None = None

        while len(seen) < target_records:
            url = self.FUNDING_HIST_URL.format(inst_id=self.inst_id)
            if after_ms is not None:
                url += f"&after={after_ms}"
            try:
                resp = self._http_get_json(url)
            except Exception as exc:
                print(f"[okx_funding] Warning: fetch stopped ({exc})")
                break

            batch = resp.get("data", [])
            if not batch:
                break

            oldest_ms = None
            added = 0
            for item in batch:
                ts_ms = int(item["fundingTime"])
                fr_bps = float(item["fundingRate"]) * 10_000.0
                if ts_ms not in seen:
                    seen[ts_ms] = fr_bps
                    added += 1
                if oldest_ms is None or ts_ms < oldest_ms:
                    oldest_ms = ts_ms

            if added == 0 or oldest_ms is None:
                break
            after_ms = oldest_ms
            time.sleep(0.15)

        rows = sorted([(ts_ms * 1_000_000, float(fr)) for ts_ms, fr in seen.items()], key=lambda x: x[0])
        out_dir = self.data_dir / "raw" / "funding" / f"symbol={self.symbol}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "funding.parquet"
        pl.DataFrame(rows, schema=FUNDING_SCHEMA, orient="row").write_parquet(out_path, compression="zstd")
        print(f"[okx_funding] Wrote {len(rows)} paginated 8h funding settlements -> {out_path}")
        return out_path

    def load_historical_trades_full(self, date_str: str) -> Path:
        """
        Downloads 100% of real trades for `date_str` from static.okx.com using vectorized Polars
        (NO truncation, NO synthetic L1 book generation).
        """
        yyyymmdd = date_str.replace("-", "")
        url = self.HIST_TRADES_URL.format(yyyymmdd=yyyymmdd, inst_id=self.inst_id, date_str=date_str)
        print(f"[okx_history] Downloading 100% real trades: {url} ...")

        req = urllib.request.Request(url, headers={"User-Agent": "QuantMatchingLab/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            zip_bytes = resp.read()

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as f:
                raw_df = pl.read_csv(f)

        # Vectorized conversion to exact fixed-point schema (fast even for 500k+ trades/day)
        trades_df = raw_df.select(
            (pl.col("created_time").cast(pl.Int64) * 1_000_000).alias("ts_exchange_ns"),
            (pl.col("created_time").cast(pl.Int64) * 1_000_000).alias("ts_local_ns"),
            pl.lit(self.symbol, dtype=pl.String).alias("symbol"),
            pl.col("trade_id").cast(pl.UInt64).alias("trade_id"),
            (pl.col("price").cast(pl.Float64) * self.price_scale).round(0).cast(pl.Int64).alias("price_raw"),
            (pl.col("size").cast(pl.Float64) * self.qty_scale).round(0).cast(pl.Int64).clip(lower_bound=1).alias("qty_raw"),
            pl.when(pl.col("side").str.to_lowercase() == "buy")
            .then(pl.lit(0, dtype=pl.UInt8))
            .otherwise(pl.lit(1, dtype=pl.UInt8))
            .alias("aggressor_side"),
        ).sort(["ts_exchange_ns", "trade_id"])

        out_dir = self.data_dir / "raw" / "trades" / f"symbol={self.symbol}" / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "part-000.parquet"
        trades_df.write_parquet(out_path, compression="zstd")
        print(f"[okx_history] Saved {trades_df.height:,} FULL real trades -> {out_path}")
        return out_path

    async def collect_ws(self, duration_s: int = 30, date_override: str | None = None) -> None:
        """Collects real 400-level L2 depth (books) + trades from OKX v5 public WebSocket."""
        l2_rows: list[tuple] = []
        trade_rows: list[tuple] = []
        date_str = date_override or datetime.now(timezone.utc).strftime("%Y-%m-%d")

        sub_msg = {
            "op": "subscribe",
            "args": [
                {"channel": "books", "instId": self.inst_id},
                {"channel": "trades", "instId": self.inst_id},
            ],
        }

        end_time = time.monotonic() + duration_s
        monotonic_seq = 0
        last_okx_seq: int | None = None

        async with websockets.connect(self.WS_PUBLIC_URL, ping_interval=20, max_size=16 * 1024 * 1024) as ws:
            await ws.send(json.dumps(sub_msg))

            while time.monotonic() < end_time:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                except asyncio.TimeoutError:
                    continue

                ts_local = time.time_ns()
                msg = json.loads(raw)
                if "event" in msg:
                    continue

                arg = msg.get("arg", {})
                channel = arg.get("channel")
                action = msg.get("action")
                data_list = msg.get("data", [])

                if channel == "books":
                    for item in data_list:
                        ts_ex = int(item["ts"]) * 1_000_000
                        okx_seq = int(item.get("seqId", 0))
                        prev_seq = int(item.get("prevSeqId", okx_seq))
                        bids = item.get("bids", [])
                        asks = item.get("asks", [])

                        if action == "snapshot":
                            monotonic_seq += 1
                            last_okx_seq = okx_seq
                            total = len(bids) + len(asks)
                            idx = 0
                            for side_id, levels in ((0, bids), (1, asks)):
                                for lvl in levels:
                                    ev_type = 0 if idx == 0 else (2 if idx == total - 1 else 1)
                                    l2_rows.append((
                                        ts_ex, ts_local, self.symbol, ev_type, side_id,
                                        self.to_price_raw(lvl[0]), self.to_qty_raw(lvl[1]), monotonic_seq,
                                    ))
                                    idx += 1
                        elif action == "update":
                            if last_okx_seq is None or prev_seq == okx_seq:
                                continue
                            monotonic_seq += 2 if prev_seq != last_okx_seq else 1
                            last_okx_seq = okx_seq

                            for lvl in bids:
                                l2_rows.append((ts_ex, ts_local, self.symbol, 3, 0, self.to_price_raw(lvl[0]), self.to_qty_raw(lvl[1]), monotonic_seq))
                            for lvl in asks:
                                l2_rows.append((ts_ex, ts_local, self.symbol, 3, 1, self.to_price_raw(lvl[0]), self.to_qty_raw(lvl[1]), monotonic_seq))

                elif channel == "trades":
                    for item in data_list:
                        ts_ex = int(item["ts"]) * 1_000_000
                        trade_id = int(item["tradeId"])
                        agg_side = 0 if item["side"] == "buy" else 1
                        trade_rows.append((ts_ex, ts_local, self.symbol, trade_id, self.to_price_raw(item["px"]), self.to_qty_raw(item["sz"]), agg_side))

        out_l2 = self.write_l2_batch(l2_rows, date_str, 0)
        out_tr = self.write_trades_batch(trade_rows, date_str, 0)
        print(f"[okx_l2] Collected {len(l2_rows)} L2 events -> {out_l2}")
        print(f"[okx_l2] Collected {len(trade_rows)} trades    -> {out_tr}")

    def run(self, mode: str = "ws", duration_s: int = 30, date_str: str | None = None, days: int = 1, force: bool = False) -> None:
        if mode == "history":
            if not date_str:
                raise ValueError("--date YYYY-MM-DD (end date) is required in history mode")
            self.fetch_paginated_funding_history(days=max(days + 30, 120))
            end_d = date_cls.fromisoformat(date_str)
            for offset in range(days - 1, -1, -1):
                d_str = (end_d - timedelta(days=offset)).isoformat()
                tr_file = self.data_dir / "raw" / "trades" / f"symbol={self.symbol}" / f"date={d_str}" / "part-000.parquet"
                if tr_file.exists() and not force:
                    # Verify cached file is not an old 25k/30k truncated file
                    n_rows = pl.scan_parquet(tr_file).select(pl.len()).collect().item()
                    if n_rows > 35_000:
                        print(f"[okx_history] Skipping {d_str} (cached full file: {n_rows:,} trades).")
                        continue
                self.load_historical_trades_full(date_str=d_str)
        else:
            asyncio.run(self.collect_ws(duration_s=duration_s, date_override=date_str))


def main() -> None:
    parser = argparse.ArgumentParser(description="OKX v5 Full Historical Trades + Funding & Live L2 WS Connector")
    parser.add_argument("--mode", choices=["ws", "history"], default="ws")
    parser.add_argument("--symbol", default="ETHUSDT_PERP")
    parser.add_argument("--inst-id", default=None)
    parser.add_argument("--date", default=None, help="YYYY-MM-DD (end date for history mode)")
    parser.add_argument("--days", type=int, default=1, help="Number of trailing days to load")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--duration-s", type=int, default=30)
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    inst_id = args.inst_id or resolve_okx_inst_id(args.symbol)
    conn = OkxConnector(args.symbol, inst_id, Path(args.config_dir), Path(args.data_dir))
    conn.run(mode=args.mode, duration_s=args.duration_s, date_str=args.date, days=args.days, force=args.force)


if __name__ == "__main__":
    main()
