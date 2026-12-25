"""Binance USD-M Perpetual Futures L2 depth + aggTrade WebSocket collector -> Parquet."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import websockets

from base import MarketConnector


class BinancePerpL2Connector(MarketConnector):
    REST_DEPTH_URL = "https://fapi.binance.com/fapi/v1/depth"
    WS_BASE_URL = "wss://fstream.binance.com/stream"

    def __init__(self, symbol: str, exchange_symbol: str, config_dir: Path, data_dir: Path) -> None:
        super().__init__(symbol, config_dir, data_dir)
        self.exchange_symbol = exchange_symbol.upper()

    async def _fetch_snapshot(self, session: aiohttp.ClientSession, limit: int = 100) -> dict:
        params = {"symbol": self.exchange_symbol, "limit": limit}
        async with session.get(self.REST_DEPTH_URL, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def collect(self, duration_s: int = 60, flush_every: int = 5000) -> None:
        stream_sym = self.exchange_symbol.lower()
        ws_url = f"{self.WS_BASE_URL}?streams={stream_sym}@depth@100ms/{stream_sym}@aggTrade"

        l2_buf: list[tuple] = []
        tr_buf: list[tuple] = []
        part_idx = 0
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        end_time = time.monotonic() + duration_s

        async with aiohttp.ClientSession() as http_session:
            async with websockets.connect(ws_url, ping_interval=20) as ws:
                snap = await self._fetch_snapshot(http_session)
                last_update_id = int(snap["lastUpdateId"])
                ts_snap = time.time_ns()

                bids = snap.get("bids", [])
                asks = snap.get("asks", [])
                total_levels = len(bids) + len(asks)
                idx = 0
                for side_id, levels in ((0, bids), (1, asks)):
                    for p_str, q_str in levels:
                        ev_type = 0 if idx == 0 else (2 if idx == total_levels - 1 else 1)
                        l2_buf.append((
                            ts_snap,
                            ts_snap,
                            self.symbol,
                            ev_type,
                            side_id,
                            self.to_price_raw(p_str),
                            self.to_qty_raw(q_str),
                            last_update_id,
                        ))
                        idx += 1

                synced = False
                seq_counter = last_update_id

                while time.monotonic() < end_time:
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue

                    ts_local = time.time_ns()
                    msg = json.loads(raw_msg)
                    stream = msg.get("stream", "")
                    data = msg.get("data", {})

                    if "@depth" in stream:
                        u_first = int(data["U"])
                        u_final = int(data["u"])
                        pu = int(data.get("pu", 0))
                        ts_ex = int(data["E"]) * 1_000_000

                        if not synced:
                            if u_final < last_update_id:
                                continue
                            if u_first <= last_update_id <= u_final:
                                synced = True
                            else:
                                continue
                        elif pu != seq_counter:
                            # Gap detected -> record exact jump so engine enters DEGRADED
                            seq_counter = u_final
                        else:
                            seq_counter = u_final

                        for p_str, q_str in data.get("b", []):
                            l2_buf.append((ts_ex, ts_local, self.symbol, 3, 0, self.to_price_raw(p_str), self.to_qty_raw(q_str), seq_counter))
                        for p_str, q_str in data.get("a", []):
                            l2_buf.append((ts_ex, ts_local, self.symbol, 3, 1, self.to_price_raw(p_str), self.to_qty_raw(q_str), seq_counter))

                    elif "@aggTrade" in stream:
                        ts_ex = int(data["T"]) * 1_000_000
                        trade_id = int(data["a"])
                        # m == True means buyer is market maker -> seller is aggressor (1)
                        agg_side = 1 if data["m"] else 0
                        tr_buf.append((ts_ex, ts_local, self.symbol, trade_id, self.to_price_raw(data["p"]), self.to_qty_raw(data["q"]), agg_side))

                    if len(l2_buf) >= flush_every:
                        self.write_l2_batch(l2_buf, date_str, part_idx)
                        l2_buf.clear()
                        if tr_buf:
                            self.write_trades_batch(tr_buf, date_str, part_idx)
                            tr_buf.clear()
                        part_idx += 1

        if l2_buf:
            self.write_l2_batch(l2_buf, date_str, part_idx)
        if tr_buf:
            self.write_trades_batch(tr_buf, date_str, part_idx)
        print(f"[binance_perp_l2] Finished collecting {self.symbol} into date={date_str} ({part_idx + 1} part(s))")

    def run(self, duration_s: int = 60) -> None:
        asyncio.run(self.collect(duration_s=duration_s))


def main() -> None:
    parser = argparse.ArgumentParser(description="Binance Futures L2 + aggTrade collector")
    parser.add_argument("--symbol", default="BTCUSDT_PERP")
    parser.add_argument("--exchange-symbol", default="BTCUSDT")
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    args = parser.parse_args()

    conn = BinancePerpL2Connector(args.symbol, args.exchange_symbol, Path(args.config_dir), Path(args.data_dir))
    conn.run(duration_s=args.duration_s)


if __name__ == "__main__":
    main()
