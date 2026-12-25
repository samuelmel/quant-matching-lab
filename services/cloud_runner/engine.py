"""
24/7 Cloud Paper-Live Strategy Engine (OKX Public Market Data -> Simulated Execution).

Runs strictly in Paper-Live mode (zero exchange API keys, zero real funds):
  - v1 (`spot_1d_long_only`, N=20, EMA=50, ATR=14, init=2.0, trail=4.0) daily at 00:02 UTC
  - cash_carry (MA 7d=21 8H periods, in>12%, out<2%, max 25%/asset, 4 assets) every 8H (00:05, 08:05, 16:05 UTC)
  - cross_sectional (disabled by default until approved via ENABLE_CROSS_SECTIONAL=true)
"""
from __future__ import annotations

import datetime as dt
import math
import os
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np

from .db import PaperLiveDB

OKX_BASE = "https://www.okx.com"
BASKET_8 = [
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "BNB-USDT-SWAP",
    "XRP-USDT-SWAP",
    "LINK-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "DOGE-USDT-SWAP",
]


class OkxPublicClient:
    def __init__(self, timeout: float = 15.0):
        self.client = httpx.Client(
            base_url=OKX_BASE,
            timeout=timeout,
            headers={"User-Agent": "quant-matching-lab-cloud/1.0"},
        )

    def get_ticker_price(self, inst_id: str) -> float:
        r = self.client.get("/api/v5/market/ticker", params={"instId": inst_id})
        r.raise_for_status()
        data = r.json().get("data", [])
        return float(data[0]["last"]) if data else 0.0

    def get_recent_1d_candles(self, inst_id: str, limit: int = 80) -> List[Dict[str, float]]:
        r = self.client.get("/api/v5/market/candles", params={"instId": inst_id, "bar": "1Dutc", "limit": str(limit)})
        r.raise_for_status()
        rows = r.json().get("data", [])
        out = []
        for row in reversed(rows):
            if str(row[8]) != "1":  # only confirmed closed daily candles
                continue
            out.append(
                {
                    "ts_ms": int(row[0]),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "vol_quote": float(row[7]),
                }
            )
        return out

    def get_recent_funding_history(self, inst_id: str, limit: int = 25) -> List[Tuple[int, float]]:
        r = self.client.get("/api/v5/public/funding-rate-history", params={"instId": inst_id, "limit": str(limit)})
        r.raise_for_status()
        rows = r.json().get("data", [])
        out = []
        for row in reversed(rows):
            rate = float(row.get("realizedRate") or row.get("fundingRate") or 0.0)
            out.append((int(row["fundingTime"]), rate))
        return out


class PaperLiveEngine:
    def __init__(self, db: PaperLiveDB):
        self.db = db
        self.okx = OkxPublicClient()
        self.enable_cross_sectional = os.getenv("ENABLE_CROSS_SECTIONAL", "false").lower() == "true"

    def _now_utc(self) -> str:
        return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _get_live_prices(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        spot_px: Dict[str, float] = {}
        perp_px: Dict[str, float] = {}
        for perp in BASKET_8:
            spot = perp.replace("-SWAP", "")
            try:
                perp_px[perp] = self.okx.get_ticker_price(perp)
                spot_px[perp] = self.okx.get_ticker_price(spot)
            except Exception as e:
                self.db.log("WARN", "system", f"Falha ao obter ticker de {perp}: {e}")
        return spot_px, perp_px

    def run_mtm_refresh(self) -> Dict[str, Any]:
        """Updates current prices, marks open positions to market, and records portfolio equity snapshot."""
        spot_px, perp_px = self._get_live_prices()
        btc_price = spot_px.get("BTC-USDT-SWAP") or perp_px.get("BTC-USDT-SWAP") or 0.0
        if btc_price > 0 and not self.db.get_kv("btc_base_price"):
            self.db.set_kv("btc_base_price", f"{btc_price:.4f}")

        # 1. Mark v1 positions
        v1_real = float(self.db.get_kv("realized_equity:v1", "10000.0"))
        v1_unreal = 0.0
        v1_notional = 0.0
        for p in self.db.get_positions("v1"):
            px = spot_px.get(p["symbol"]) or perp_px.get(p["symbol"]) or p["current_price"]
            unreal = (px - p["entry_price"]) * p["qty"]
            unreal_pct = 100.0 * (px / p["entry_price"] - 1.0) if p["entry_price"] > 0 else 0.0
            p["current_price"] = px
            p["notional"] = px * p["qty"]
            p["unrealized_pnl"] = unreal
            p["unrealized_pnl_pct"] = unreal_pct
            self.db.upsert_position(p)
            v1_unreal += unreal
            v1_notional += p["notional"]
        v1_eq = v1_real + v1_unreal
        v1_exp = 100.0 * v1_notional / v1_eq if v1_eq > 0 else 0.0
        self.db.record_equity_snapshot("v1", v1_eq, v1_real, v1_unreal, v1_exp, btc_price)

        # 2. Mark cash_carry positions (delta-neutral basis MTM)
        cc_real = float(self.db.get_kv("realized_equity:cash_carry", "10000.0"))
        cc_unreal = 0.0
        cc_alloc = 0.0
        for p in self.db.get_positions("cash_carry"):
            s_px = spot_px.get(p["symbol"], p["current_price"])
            p_px = perp_px.get(p["symbol"], p["perp_current_price"])
            basis_unreal = p["qty"] * ((s_px - p["entry_price"]) + (p["perp_entry_price"] - p_px))
            p["current_price"] = s_px
            p["perp_current_price"] = p_px
            p["unrealized_pnl"] = basis_unreal
            p["unrealized_pnl_pct"] = 100.0 * basis_unreal / p["notional"] if p["notional"] > 0 else 0.0
            self.db.upsert_position(p)
            cc_unreal += basis_unreal
            cc_alloc += p["notional"]
        cc_eq = cc_real + cc_unreal
        cc_exp = 100.0 * cc_alloc / cc_eq if cc_eq > 0 else 0.0
        self.db.record_equity_snapshot("cash_carry", cc_eq, cc_real, cc_unreal, cc_exp, btc_price)

        # 3. Consolidated portfolio (v1 + cash_carry overlay on idle cash)
        port_real = 10_000.0 + (v1_real - 10_000.0) + (cc_real - 10_000.0)
        port_unreal = v1_unreal + cc_unreal
        port_eq = port_real + port_unreal
        port_exp = min(100.0, 100.0 * (v1_notional + cc_alloc) / port_eq) if port_eq > 0 else 0.0
        self.db.record_equity_snapshot("portfolio", port_eq, port_real, port_unreal, port_exp, btc_price)

        now = self._now_utc()
        self.db.set_kv("last_sync_utc", now)
        self.db.set_kv("scheduler_health", "healthy")
        return {"ts_utc": now, "btc_price": btc_price, "portfolio_equity": round(port_eq, 2)}

    def run_v1_daily_cycle(self) -> None:
        """Daily 00:02 UTC cycle for frozen v1 (`spot_1d_long_only`, N=20, EMA=50, ATR=14, init=2.0, trail=4.0)."""
        self.db.log("INFO", "v1", "Iniciando ciclo diario v1 (Spot 1D Long-Only, trail=4.0)...")
        open_map = {p["symbol"]: p for p in self.db.get_positions("v1")}
        v1_real = float(self.db.get_kv("realized_equity:v1", "10000.0"))
        actions = 0

        for sym in BASKET_8:
            try:
                candles = self.okx.get_recent_1d_candles(sym, limit=75)
                if len(candles) < 52:
                    continue
            except Exception as e:
                self.db.log("ERROR", "v1", f"Erro ao baixar candles 1D de {sym}: {e}")
                continue

            closes = np.array([c["close"] for c in candles], dtype=np.float64)
            highs = np.array([c["high"] for c in candles], dtype=np.float64)
            lows = np.array([c["low"] for c in candles], dtype=np.float64)
            vols = np.array([c["vol_quote"] for c in candles], dtype=np.float64)

            # Causal EMA-50
            alpha = 2.0 / 51.0
            ema = float(np.mean(closes[:50]))
            for c_val in closes[50:]:
                ema = alpha * c_val + (1.0 - alpha) * ema

            # Causal Wilder ATR-14
            tr = np.maximum(highs[1:] - lows[1:], np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])))
            atr = float(np.mean(tr[:14]))
            for t_val in tr[14:]:
                atr = (atr * 13.0 + t_val) / 14.0

            donchian_20 = float(np.max(highs[-21:-1]))
            liq_30d = float(np.mean(vols[-31:-1]))
            last_c = candles[-1]
            spot_px = self.okx.get_ticker_price(sym.replace("-SWAP", ""))

            if sym in open_map:
                pos = open_map[sym]
                # Worst-case stop check on last closed candle
                if last_c["low"] <= pos["stop_price"] or spot_px <= pos["stop_price"]:
                    raw_exit = min(spot_px, pos["stop_price"])
                    exec_exit = raw_exit * (1.0 - 0.0010)  # 10 bps stop slippage
                    fee = pos["qty"] * exec_exit * 0.0010
                    slip = pos["qty"] * (raw_exit - exec_exit)
                    pnl = (exec_exit - pos["entry_price"]) * pos["qty"] - fee
                    v1_real += pnl
                    self.db.set_kv("realized_equity:v1", f"{v1_real:.6f}")
                    self.db.delete_position("v1", sym)
                    self.db.record_trade("v1", sym, "SELL", "STOP_EXIT", pos["qty"], exec_exit, pos["qty"] * exec_exit, fee, slip, pnl, "Trailing Stop acionado")
                    self.db.log("INFO", "v1", f"Encerrou Long {sym} por Trailing Stop @ ${exec_exit:.4f} (PnL ${pnl:+.2f})")
                    actions += 1
                else:
                    hh = max(pos["highest_high"], last_c["high"])
                    new_stop = max(pos["stop_price"], hh - 4.0 * atr)
                    pos["highest_high"] = hh
                    pos["stop_price"] = new_stop
                    pos["current_price"] = spot_px
                    self.db.upsert_position(pos)
            else:
                # Check breakout entry
                if liq_30d >= 50_000_000.0 and last_c["close"] > donchian_20 and last_c["close"] > ema and atr > 0:
                    curr_positions = self.db.get_positions("v1")
                    curr_unreal = sum(p["unrealized_pnl"] for p in curr_positions)
                    curr_eq = v1_real + curr_unreal
                    curr_gross = sum(p["notional"] for p in curr_positions)
                    curr_heat = sum(max(0.0, (p["entry_price"] - p["stop_price"]) * p["qty"]) for p in curr_positions)

                    exec_entry = spot_px * (1.0 + 0.0005)
                    stop_dist_pct = (2.0 * atr) / spot_px
                    target_not = (curr_eq * 0.0075) / stop_dist_pct
                    notional = min(target_not, 0.35 * curr_eq, max(0.0, curr_eq - curr_gross))
                    qty = notional / exec_entry if exec_entry > 0 else 0.0
                    init_stop = exec_entry - 2.0 * atr
                    new_risk = max(0.0, (exec_entry - init_stop) * qty)

                    if notional >= 50.0 and (curr_heat + new_risk) <= 0.04 * curr_eq:
                        fee = notional * 0.0010
                        slip = qty * (exec_entry - spot_px)
                        v1_real -= fee
                        self.db.set_kv("realized_equity:v1", f"{v1_real:.6f}")
                        self.db.upsert_position(
                            {
                                "strategy": "v1",
                                "symbol": sym,
                                "side": "LONG",
                                "qty": qty,
                                "entry_price": exec_entry,
                                "current_price": spot_px,
                                "perp_entry_price": 0.0,
                                "perp_current_price": 0.0,
                                "notional": notional,
                                "stop_price": init_stop,
                                "highest_high": exec_entry,
                                "unrealized_pnl": 0.0,
                                "unrealized_pnl_pct": 0.0,
                                "funding_accrued": 0.0,
                                "opened_at_utc": self._now_utc(),
                            }
                        )
                        self.db.record_trade("v1", sym, "BUY", "ENTRY", qty, exec_entry, notional, fee, slip, -fee, f"Rompimento Donchian 20d > ${donchian_20:.4f}")
                        self.db.log("INFO", "v1", f"Entrou Long {sym} @ ${exec_entry:.4f} (notional ${notional:.2f}, stop ${init_stop:.4f})")
                        actions += 1

        if actions == 0:
            self.db.log("INFO", "v1", "Ciclo diario concluido — manteve posicoes/caixa sem novos rompimentos.")
        self.db.set_kv("last_v1_cycle_utc", self._now_utc())
        self.run_mtm_refresh()

    def run_cash_carry_8h_cycle(self) -> None:
        """8H cycle (00:05, 08:05, 16:05 UTC) for Delta-Neutral Cash & Carry."""
        self.db.log("INFO", "cash_carry", "Iniciando ciclo 8H Cash & Carry (funding + basis OKX)...")
        open_map = {p["symbol"]: p for p in self.db.get_positions("cash_carry")}
        cc_real = float(self.db.get_kv("realized_equity:cash_carry", "10000.0"))
        spot_px, perp_px = self._get_live_prices()
        candidates: List[Tuple[float, str]] = []

        for sym in BASKET_8:
            try:
                hist = self.okx.get_recent_funding_history(sym, limit=21)
                if len(hist) < 21:
                    continue
            except Exception as e:
                self.db.log("WARN", "cash_carry", f"Erro ao ler funding de {sym}: {e}")
                continue

            rates = [r for _, r in hist[-21:]]
            last_rate = rates[-1]
            ma_ann_pct = float(np.mean(rates) * 3.0 * 365.0 * 100.0)
            s_px = spot_px.get(sym, 0.0)
            p_px = perp_px.get(sym, 0.0)
            if s_px <= 0 or p_px <= 0:
                continue

            if sym in open_map:
                pos = open_map[sym]
                # Accrue 8H funding on short perp leg
                fund_cf = (pos["qty"] * p_px) * last_rate
                cc_real += fund_cf
                pos["funding_accrued"] += fund_cf
                self.db.set_kv("realized_equity:cash_carry", f"{cc_real:.6f}")
                self.db.upsert_position(pos)
                self.db.log("INFO", "cash_carry", f"Coletou ${fund_cf:+.2f} de funding em {sym} (taxa 8H={last_rate*100:.4f}%)")

                if ma_ann_pct < 2.0:
                    basis_pnl = pos["qty"] * ((s_px - pos["entry_price"]) + (pos["perp_entry_price"] - p_px))
                    fee = pos["qty"] * (s_px * 0.0008 + p_px * 0.0002)
                    slip = pos["qty"] * (s_px * 0.0002 + p_px * 0.0002)
                    cc_real += basis_pnl - fee - slip
                    self.db.set_kv("realized_equity:cash_carry", f"{cc_real:.6f}")
                    self.db.delete_position("cash_carry", sym)
                    self.db.record_trade("cash_carry", sym, "CLOSE", "EXIT", pos["qty"], s_px, pos["notional"], fee, slip, pos["funding_accrued"] + basis_pnl - fee - slip, f"MA7d funding caiu para {ma_ann_pct:.2f}% < 2%")
                    self.db.log("INFO", "cash_carry", f"Encerrou Cash & Carry {sym} (MA7d={ma_ann_pct:.2f}% < 2%)")
            elif ma_ann_pct > 12.0:
                candidates.append((ma_ann_pct, sym))

        # Open new carry positions up to 4 simultaneous (25% each)
        candidates.sort(key=lambda x: (-x[0], x[1]))
        curr_open = self.db.get_positions("cash_carry")
        for ma_ann, sym in candidates:
            if len(curr_open) >= 4:
                break
            s_px = spot_px.get(sym, 0.0)
            p_px = perp_px.get(sym, 0.0)
            used = sum(p["notional"] for p in curr_open)
            cap = min(0.25 * cc_real, max(0.0, cc_real - used))
            if cap < 50.0 or s_px <= 0 or p_px <= 0:
                continue
            qty = (0.5 * cap) / s_px
            fee = qty * (s_px * 0.0008 + p_px * 0.0002)
            slip = qty * (s_px * 0.0002 + p_px * 0.0002)
            cc_real -= fee + slip
            self.db.set_kv("realized_equity:cash_carry", f"{cc_real:.6f}")
            new_pos = {
                "strategy": "cash_carry",
                "symbol": sym,
                "side": "DELTA_NEUTRAL",
                "qty": qty,
                "entry_price": s_px,
                "current_price": s_px,
                "perp_entry_price": p_px,
                "perp_current_price": p_px,
                "notional": cap,
                "stop_price": 0.0,
                "highest_high": 0.0,
                "unrealized_pnl": 0.0,
                "unrealized_pnl_pct": 0.0,
                "funding_accrued": 0.0,
                "opened_at_utc": self._now_utc(),
            }
            self.db.upsert_position(new_pos)
            curr_open.append(new_pos)
            self.db.record_trade("cash_carry", sym, "DELTA_NEUTRAL", "ENTRY", qty, s_px, cap, fee, slip, -(fee + slip), f"Funding MA7d={ma_ann:.1f}% a.a. > 12%")
            self.db.log("INFO", "cash_carry", f"Abriu Cash & Carry {sym} (cap ${cap:.2f}, MA7d={ma_ann:.1f}% a.a.)")

        if not candidates and not open_map:
            self.db.log("INFO", "cash_carry", "Ciclo 8H concluido — nenhum ativo acima de 12% a.a. de funding; manteve em caixa.")
        self.db.set_kv("last_cc_cycle_utc", self._now_utc())
        self.run_mtm_refresh()
