"""OKX v5 Market Connector (Perpetual & Spot):
  - Live L2 400-level Order Book + Trades via WebSocket (wss://ws.okx.com/ws/v5/public)
  - Historical daily trades archive loader from static.okx.com (with optional L1 reconstruction)
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import websockets

from base import MarketConnector


class OkxConnector(MarketConnector):
    WS_PUBLIC_URL = "wss://ws.okx.com/ws/v5/public"
    HIST_TRADES_URL = (
        "https://static.okx.com/cdn/okex/traderecords/trades/daily/"
        "{yyyymmdd}/{inst_id}-trades-{date_str}.zip"
    )

    def __init__(self, symbol: str, inst_id: str, config_dir: Path, data_dir: Path) -> None:
        super().__init__(symbol, config_dir, data_dir)
        self.inst_id = inst_id.upper()

    async def collect_ws(self, duration_s: int = 30, date_override: str | None = None) -> None:
        """Collects real-time L2 depth (books) + trades from OKX v5 public WebSocket."""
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
                                        ts_ex,
                                        ts_local,
                                        self.symbol,
                                        ev_type,
                                        side_id,
                                        self.to_price_raw(lvl[0]),
                                        self.to_qty_raw(lvl[1]),
                                        monotonic_seq,
                                    ))
                                    idx += 1
                        elif action == "update":
                            if last_okx_seq is None:
                                continue
                            # OKX heartbeat update (prevSeqId == seqId) -> no changes
                            if prev_seq == okx_seq:
                                continue
                            # Detect real sequence gap so Engine marks DEGRADED
                            if prev_seq != last_okx_seq:
                                monotonic_seq += 2
                            else:
                                monotonic_seq += 1
                            last_okx_seq = okx_seq

                            for lvl in bids:
                                l2_rows.append((
                                    ts_ex,
                                    ts_local,
                                    self.symbol,
                                    3,
                                    0,
                                    self.to_price_raw(lvl[0]),
                                    self.to_qty_raw(lvl[1]),
                                    monotonic_seq,
                                ))
                            for lvl in asks:
                                l2_rows.append((
                                    ts_ex,
                                    ts_local,
                                    self.symbol,
                                    3,
                                    1,
                                    self.to_price_raw(lvl[0]),
                                    self.to_qty_raw(lvl[1]),
                                    monotonic_seq,
                                ))

                elif channel == "trades":
                    for item in data_list:
                        ts_ex = int(item["ts"]) * 1_000_000
                        trade_id = int(item["tradeId"])
                        agg_side = 0 if item["side"] == "buy" else 1
                        trade_rows.append((
                            ts_ex,
                            ts_local,
                            self.symbol,
                            trade_id,
                            self.to_price_raw(item["px"]),
                            self.to_qty_raw(item["sz"]),
                            agg_side,
                        ))

        out_l2 = self.write_l2_batch(l2_rows, date_str, 0)
        out_tr = self.write_trades_batch(trade_rows, date_str, 0)
        print(f"[okx_l2] Collected {len(l2_rows)} L2 events -> {out_l2}")
        print(f"[okx_l2] Collected {len(trade_rows)} trades    -> {out_tr}")

    def load_historical_trades(self, date_str: str, max_rows: int = 200_000) -> None:
        """
        Downloads official OKX daily historical trades ZIP from static.okx.com
        (supports both Perp e.g. BTC-USDT-SWAP and Spot e.g. BTC-USDT)
        and synthesizes a consistent L1 BBO book stream for immediate backtesting.
        """
        yyyymmdd = date_str.replace("-", "")
        url = self.HIST_TRADES_URL.format(yyyymmdd=yyyymmdd, inst_id=self.inst_id, date_str=date_str)
        print(f"[okx_history] Downloading {url} ...")

        req = urllib.request.Request(url, headers={"User-Agent": "QuantMatchingLab/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            zip_bytes = resp.read()

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as f:
                df = pl.read_csv(f, n_rows=max_rows)

        # OKX trades CSV columns: instrument_name,trade_id,side,size,price,created_time
        tick = int(self.inst_cfg["tick_size_raw"])
        trade_rows: list[tuple] = []
        l2_rows: list[tuple] = []

        seq = 1
        prev_bid = None
        prev_ask = None

        for idx, r in enumerate(df.iter_rows(named=True)):
            ts_ms = int(r["created_time"])
            ts_ns = ts_ms * 1_000_000
            trade_id = int(r["trade_id"])
            price_raw = self.to_price_raw(r["price"])
            qty_raw = max(1, self.to_qty_raw(r["size"]))
            agg_side = 0 if str(r["side"]).lower() == "buy" else 1

            trade_rows.append((ts_ns, ts_ns, self.symbol, trade_id, price_raw, qty_raw, agg_side))

            # Reconstruct top-of-book around trade print (1 tick spread)
            bid_p = price_raw - tick if agg_side == 0 else price_raw
            ask_p = price_raw if agg_side == 0 else price_raw + tick
            if bid_p >= ask_p:
                ask_p = bid_p + tick

            if idx == 0:
                l2_rows.append((ts_ns, ts_ns, self.symbol, 0, 0, bid_p, qty_raw * 5, seq))
                l2_rows.append((ts_ns, ts_ns, self.symbol, 2, 1, ask_p, qty_raw * 5, seq))
            else:
                if prev_bid is not None and prev_bid != bid_p:
                    seq += 1
                    l2_rows.append((ts_ns, ts_ns, self.symbol, 3, 0, prev_bid, 0, seq))
                if prev_ask is not None and prev_ask != ask_p:
                    seq += 1
                    l2_rows.append((ts_ns, ts_ns, self.symbol, 3, 1, prev_ask, 0, seq))

                seq += 1
                l2_rows.append((ts_ns, ts_ns, self.symbol, 3, 0, bid_p, qty_raw * 5, seq))
                seq += 1
                l2_rows.append((ts_ns, ts_ns, self.symbol, 3, 1, ask_p, qty_raw * 5, seq))

            prev_bid = bid_p
            prev_ask = ask_p

        out_l2 = self.write_l2_batch(l2_rows, date_str, 0)
        out_tr = self.write_trades_batch(trade_rows, date_str, 0)
        print(f"[okx_history] Loaded {len(trade_rows)} historical trades -> {out_tr}")
        print(f"[okx_history] Built  {len(l2_rows)} L1 book events          -> {out_l2}")

    def run(self, mode: str = "ws", duration_s: int = 30, date_str: str | None = None, max_rows: int = 200_000) -> None:
        if mode == "history":
            if not date_str:
                raise ValueError("--date YYYY-MM-DD is required in history mode")
            self.load_historical_trades(date_str=date_str, max_rows=max_rows)
        else:
            asyncio.run(self.collect_ws(duration_s=duration_s, date_override=date_str))


def main() -> None:
    parser = argparse.ArgumentParser(description="OKX v5 L2 WebSocket & Historical Trades Connector (Perp & Spot)")
    parser.add_argument("--mode", choices=["ws", "history"], default="ws")
    parser.add_argument("--symbol", default="BTCUSDT_PERP", help="Normalized symbol in instruments.yaml (BTCUSDT_PERP or BTCUSDT_SPOT)")
    parser.add_argument("--inst-id", default=None, help="OKX instId (default: BTC-USDT-SWAP for PERP, BTC-USDT for SPOT)")
    parser.add_argument("--date", default=None, help="YYYY-MM-DD (required for history mode)")
    parser.add_argument("--duration-s", type=int, default=30, help="Collection duration in seconds (ws mode)")
    parser.add_argument("--max-rows", type=int, default=200_000, help="Max historical trade rows to load")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    inst_id = args.inst_id or ("BTC-USDT-SWAP" if "PERP" in args.symbol.upper() else "BTC-USDT")
    conn = OkxConnector(args.symbol, inst_id, Path(args.config_dir), Path(args.data_dir))
    conn.run(mode=args.mode, duration_s=args.duration_s, date_str=args.date, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
