"""OKX v5 Market Connector (Perpetual & Spot — BTC/ETH):
  - Live L2 400-level Order Book + Trades via WebSocket (wss://ws.okx.com/ws/v5/public)
  - Historical daily trades archive loader (single day or 30-90 day range) from static.okx.com
  - Historical Funding Rate & Open Interest fetcher from OKX v5 public REST API -> derivatives Parquet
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

DERIVATIVES_SCHEMA = {
    "ts_exchange_ns": pl.Int64,
    "funding_rate_bps": pl.Float32,
    "oi_delta_pct": pl.Float32,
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
    OI_HIST_URL = "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy={ccy}&period=5m"

    def __init__(self, symbol: str, inst_id: str, config_dir: Path, data_dir: Path) -> None:
        super().__init__(symbol, config_dir, data_dir)
        self.inst_id = inst_id.upper()

    def _http_get_json(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "QuantMatchingLab/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_derivatives_for_date(self, date_str: str) -> Path | None:
        """
        Fetches OKX historical Funding Rate (8h) and 5m Open Interest % change,
        writes aligned derivatives events for `date_str` into data/raw/derivatives/.
        """
        if not self.inst_id.endswith("-SWAP"):
            return None

        ccy = self.inst_id.split("-")[0]
        day_start_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        day_start_ms = int(day_start_dt.timestamp() * 1000)
        day_end_ms = day_start_ms + 86_400_000

        funding_points: list[tuple[int, float]] = []
        try:
            fr_resp = self._http_get_json(self.FUNDING_HIST_URL.format(inst_id=self.inst_id))
            for item in fr_resp.get("data", []):
                ts_ms = int(item["fundingTime"])
                fr_bps = float(item["fundingRate"]) * 10_000.0
                funding_points.append((ts_ms, fr_bps))
            funding_points.sort(key=lambda x: x[0])
        except Exception as exc:
            print(f"[okx_deriv] Warning: funding rate fetch failed ({exc})")

        oi_points: list[tuple[int, float]] = []
        bar_ms = 300_000  # 5m bar duration -> shift open ts to close ts to prevent 5m look-ahead bias!
        try:
            oi_resp = self._http_get_json(self.OI_HIST_URL.format(ccy=ccy))
            raw_oi = sorted(
                [(int(r[0]), float(r[1])) for r in oi_resp.get("data", [])],
                key=lambda x: x[0],
            )
            for idx in range(1, len(raw_oi)):
                prev_oi = raw_oi[idx - 1][1]
                cur_open_ts, cur_oi = raw_oi[idx]
                cur_close_ts = cur_open_ts + bar_ms
                delta_pct = ((cur_oi - prev_oi) / prev_oi * 100.0) if prev_oi > 0 else 0.0
                if day_start_ms <= cur_close_ts < day_end_ms:
                    oi_points.append((cur_close_ts, delta_pct))
        except Exception as exc:
            print(f"[okx_deriv] Warning: OI history fetch failed ({exc})")

        def latest_funding_bps(ts_ms: int) -> float:
            val = 0.0
            for ft, fr in funding_points:
                if ft <= ts_ms:
                    val = fr
                else:
                    break
            return val

        rows: list[tuple[int, float, float]] = []
        # Always emit start-of-day funding baseline
        rows.append((day_start_ms * 1_000_000, float(latest_funding_bps(day_start_ms)), 0.0))

        for ts_ms, oi_delta in oi_points:
            rows.append((ts_ms * 1_000_000, float(latest_funding_bps(ts_ms)), float(oi_delta)))

        for ft, fr in funding_points:
            if day_start_ms <= ft < day_end_ms:
                rows.append((ft * 1_000_000, float(fr), 0.0))

        rows.sort(key=lambda r: r[0])

        out_dir = self.data_dir / "raw" / "derivatives" / f"symbol={self.symbol}" / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "part-000.parquet"
        pl.DataFrame(rows, schema=DERIVATIVES_SCHEMA, orient="row").write_parquet(out_path, compression="zstd")
        print(f"[okx_deriv] Wrote {len(rows)} funding/OI records -> {out_path}")
        return out_path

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

    def load_historical_trades(self, date_str: str, max_rows: int = 200_000) -> None:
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
        self.fetch_derivatives_for_date(date_str)

    def run(self, mode: str = "ws", duration_s: int = 30, date_str: str | None = None, days: int = 1, max_rows: int = 200_000) -> None:
        if mode == "history":
            if not date_str:
                raise ValueError("--date YYYY-MM-DD (end date) is required in history mode")
            end_d = date_cls.fromisoformat(date_str)
            for offset in range(days - 1, -1, -1):
                d_str = (end_d - timedelta(days=offset)).isoformat()
                l2_file = self.data_dir / "raw" / "l2_book" / f"symbol={self.symbol}" / f"date={d_str}" / "part-000.parquet"
                if l2_file.exists():
                    print(f"[okx_history] Skipping {d_str} (already cached).")
                    continue
                self.load_historical_trades(date_str=d_str, max_rows=max_rows)
        else:
            asyncio.run(self.collect_ws(duration_s=duration_s, date_override=date_str))


def main() -> None:
    parser = argparse.ArgumentParser(description="OKX v5 L2 WebSocket, Historical Trades & Derivatives Connector")
    parser.add_argument("--mode", choices=["ws", "history"], default="ws")
    parser.add_argument("--symbol", default="ETHUSDT_PERP", help="BTCUSDT_PERP, ETHUSDT_PERP, BTCUSDT_SPOT")
    parser.add_argument("--inst-id", default=None, help="OKX instId override")
    parser.add_argument("--date", default=None, help="YYYY-MM-DD (end date for history mode)")
    parser.add_argument("--days", type=int, default=1, help="Number of trailing days to load in history mode (e.g. 30 or 90)")
    parser.add_argument("--duration-s", type=int, default=30, help="Collection duration in seconds (ws mode)")
    parser.add_argument("--max-rows", type=int, default=200_000, help="Max historical trade rows per day")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    inst_id = args.inst_id or resolve_okx_inst_id(args.symbol)
    conn = OkxConnector(args.symbol, inst_id, Path(args.config_dir), Path(args.data_dir))
    conn.run(mode=args.mode, duration_s=args.duration_s, date_str=args.date, days=args.days, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
