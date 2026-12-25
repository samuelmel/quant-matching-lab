#!/usr/bin/env python3
"""
Etapa 1 — Diagnóstico Long vs. Short no 4H já salvo (ZERO gasto de N).
Lê data/results/run_id=dev_trend4h_n60_t35/fills.parquet via DuckDB,
pareia cada ENTRY com seu STOP_EXIT por símbolo e reporta:
  1. Quebra consolidada LONG vs. SHORT
  2. Quebra anual por lado (2022, 2023, 2024, 2025-H1)
  3. Quebra por ativo e lado (8 moedas)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np


def calc_pf(vals: np.ndarray) -> float:
    gains = float(vals[vals > 0.0].sum())
    losses = float(-vals[vals < 0.0].sum())
    if losses <= 0.0:
        return float("inf") if gains > 0.0 else 0.0
    return gains / losses


def summarize(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "payoff": 0.0,
            "gross_pnl": 0.0,
            "fees": 0.0,
            "slippage": 0.0,
            "net_funding": 0.0,
            "net_pnl": 0.0,
            "pf_net": 0.0,
        }
    net = np.array([t["net_pnl"] for t in trades], dtype=np.float64)
    wins = net[net > 0.0]
    losses = net[net <= 0.0]
    avg_w = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_l = float(abs(losses.mean())) if len(losses) > 0 else 0.0
    return {
        "trades": n,
        "win_rate_pct": round(100.0 * len(wins) / n, 2),
        "payoff": round(avg_w / avg_l, 4) if avg_l > 0.0 else 0.0,
        "gross_pnl": round(sum(t["gross_pnl"] for t in trades), 2),
        "fees": round(sum(t["fees"] for t in trades), 2),
        "slippage": round(sum(t["slippage"] for t in trades), 2),
        "net_funding": round(sum(t["funding"] for t in trades), 2),
        "net_pnl": round(float(net.sum()), 2),
        "pf_net": round(calc_pf(net), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Long vs Short 4H Diagnostic (0 N spent)")
    parser.add_argument("--run-id", default="dev_trend4h_n60_t35")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    fills_path = Path(args.data_dir) / "results" / f"run_id={args.run_id}" / "fills.parquet"
    if not fills_path.exists():
        raise FileNotFoundError(f"Missing {fills_path}")

    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT symbol, side, event, ts_ns, fee_usd, slippage_usd, funding_accrued_usd, gross_pnl_usd, net_pnl_usd
        FROM read_parquet('{fills_path}')
        ORDER BY ts_ns, symbol, CASE WHEN event='STOP_EXIT' THEN 0 ELSE 1 END
        """
    ).fetchall()

    # Pair ENTRY with STOP_EXIT per symbol
    open_entry: Dict[str, tuple] = {}
    closed_trades: List[Dict[str, Any]] = []

    for sym, side, event, ts_ns, fee, slip, fund, gross, net in rows:
        if event == "ENTRY":
            open_entry[sym] = (int(side), float(fee), float(slip))
        elif event == "STOP_EXIT":
            ent = open_entry.pop(sym, (-int(side), 0.0, 0.0))
            pos_side = "LONG" if ent[0] == 1 else "SHORT"
            closed_trades.append(
                {
                    "symbol": sym,
                    "pos_side": pos_side,
                    "ts_ns": int(ts_ns),
                    "gross_pnl": float(gross),
                    "fees": ent[1] + float(fee),
                    "slippage": ent[2] + float(slip),
                    "funding": float(fund),
                    "net_pnl": float(net),
                }
            )

    consolidated = {
        "LONG": summarize([t for t in closed_trades if t["pos_side"] == "LONG"]),
        "SHORT": summarize([t for t in closed_trades if t["pos_side"] == "SHORT"]),
    }

    periods = [
        ("2022", dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)),
        ("2023", dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)),
        ("2024", dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)),
        ("2025-H1", dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc)),
    ]
    annual_by_side: Dict[str, Any] = {}
    for label, d_s, d_e in periods:
        s_ns, e_ns = int(d_s.timestamp() * 1e9), int(d_e.timestamp() * 1e9)
        sub = [t for t in closed_trades if s_ns <= t["ts_ns"] < e_ns]
        annual_by_side[label] = {
            "LONG": summarize([t for t in sub if t["pos_side"] == "LONG"]),
            "SHORT": summarize([t for t in sub if t["pos_side"] == "SHORT"]),
        }

    symbols = sorted({t["symbol"] for t in closed_trades})
    by_asset_side: Dict[str, Any] = {}
    for sym in symbols:
        sub = [t for t in closed_trades if t["symbol"] == sym]
        by_asset_side[sym] = {
            "LONG": summarize([t for t in sub if t["pos_side"] == "LONG"]),
            "SHORT": summarize([t for t in sub if t["pos_side"] == "SHORT"]),
        }

    out = {
        "run_id": args.run_id,
        "total_closed_trades": len(closed_trades),
        "consolidated_by_side": consolidated,
        "annual_by_side": annual_by_side,
        "by_asset_and_side": by_asset_side,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
