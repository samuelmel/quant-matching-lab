#!/usr/bin/env python3
"""
Statistical Significance & Hard Gate Evaluator for EUR/USD 24-month Dev Replay.

Evaluates fills.parquet + equity_curve.parquet via DuckDB + NumPy + SciPy:
  - Per-trade pairing (ENTRY + EXIT) -> Gross PnL, Fixed Commissions, Net PnL
  - MTM reconciliation vs Realized Net PnL (confirms $0.00 divergence)
  - Gross & Net Profit Factor, Win Rate, Max Drawdown MTM, Annualized Sharpe, Concatenated DSR
  - One-sided t-test on per-trade Gross PnL (H0: mean <= 0)
  - 95% Bootstrap CI on mean per-trade Gross PnL (10,000 resamples, seed=42)
  - Annual stability split: Year 1 (2024-10-01..2025-09-30) vs Year 2 (2025-10-01..2026-09-30)
  - 4-condition Hard Gate verdict
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
from scipy import stats


def calc_pf(values: np.ndarray) -> float:
    gains = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    if losses <= 0.0:
        return float("inf") if gains > 0.0 else 0.0
    return gains / losses


def summarize_trades(gross: np.ndarray, fees: np.ndarray, net: np.ndarray) -> Dict[str, Any]:
    n = int(len(gross))
    if n == 0:
        return {
            "trades": 0,
            "gross_pnl": 0.0,
            "total_fees": 0.0,
            "net_pnl": 0.0,
            "win_rate_net_pct": 0.0,
            "win_rate_gross_pct": 0.0,
            "profit_factor_gross": 0.0,
            "profit_factor_net": 0.0,
        }
    return {
        "trades": n,
        "gross_pnl": round(float(gross.sum()), 6),
        "total_fees": round(float(fees.sum()), 6),
        "net_pnl": round(float(net.sum()), 6),
        "win_rate_net_pct": round(100.0 * float((net > 0).sum()) / n, 2),
        "win_rate_gross_pct": round(100.0 * float((gross > 0).sum()) / n, 2),
        "profit_factor_gross": round(calc_pf(gross), 4),
        "profit_factor_net": round(calc_pf(net), 4),
    }


def evaluate_hard_gate(
    run_id: str,
    symbol: str,
    config_dir: Path,
    data_dir: Path,
    quote_scale: float = 1e4,
    n_trials: int | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    fills_path = data_dir / "results" / f"run_id={run_id}" / "fills.parquet"
    eq_path = data_dir / "results" / f"run_id={run_id}" / "equity_curve.parquet"

    if not fills_path.exists() or not eq_path.exists():
        raise FileNotFoundError(f"Missing results Parquet files for run_id={run_id}")

    # Load trials counter if n_trials not provided
    tc_path = data_dir / "models" / "trials_counter.json"
    if n_trials is None:
        n_trials = int(json.loads(tc_path.read_text()).get("n_trials", 1)) if tc_path.exists() else 1

    # Invoke report.py for exact Concatenated DSR, Sharpe, MaxDD MTM
    rep_cmd = [
        sys.executable,
        str(Path(__file__).parent / "report.py"),
        "--config-dir", str(config_dir),
        "--data-dir", str(data_dir),
        "--run-id", run_id,
        "--symbol", symbol,
        "--n-trials", str(n_trials),
    ]
    rep_out = subprocess.run(rep_cmd, capture_output=True, text=True, check=True)
    base_report = json.loads(rep_out.stdout)

    con = duckdb.connect()
    fills_rows = con.execute(
        f"""
        SELECT ts_execution_ns, exit_reason, fee_quote_raw, realized_pnl_quote_raw
        FROM read_parquet('{fills_path}')
        ORDER BY ts_execution_ns, order_id
        """
    ).fetchall()

    # Pair each ENTRY with its subsequent EXIT fill into independent round-trip trades
    trades: List[Dict[str, Any]] = []
    open_entry_fee = None
    exit_counts: Dict[str, int] = {}

    for ts_ns, reason, fee_raw, net_raw in fills_rows:
        exit_counts[reason] = exit_counts.get(reason, 0) + 1
        if reason == "ENTRY":
            open_entry_fee = float(fee_raw) / quote_scale
        else:
            exit_fee = float(fee_raw) / quote_scale
            # AccountingEngine stores realized_pnl_quote_raw = gross_realized - exit_fee on exit fill
            exit_gross = (float(net_raw) + float(fee_raw)) / quote_scale
            entry_fee = open_entry_fee if open_entry_fee is not None else 0.0
            total_trade_fee = entry_fee + exit_fee
            total_trade_net = exit_gross - total_trade_fee
            ts_sec = ts_ns / 1e9
            # UTC date string via DuckDB or datetime
            trades.append(
                {
                    "ts_ns": int(ts_ns),
                    "gross": exit_gross,
                    "fees": total_trade_fee,
                    "net": total_trade_net,
                    "exit_reason": reason,
                }
            )
            open_entry_fee = None

    # MTM equity reconciliation
    mtm_row = con.execute(
        f"""
        SELECT arg_min(total_equity_quote_raw, ts_ns) / {quote_scale} AS eq_start,
               arg_max(total_equity_quote_raw, ts_ns) / {quote_scale} AS eq_end,
               MAX(drawdown_bps) AS max_dd_bps
        FROM read_parquet('{eq_path}')
        """
    ).fetchone()
    eq_start, eq_end, max_dd_bps = float(mtm_row[0]), float(mtm_row[1]), int(mtm_row[2])
    net_pnl_mtm = round(eq_end - eq_start, 6)

    gross_arr = np.array([t["gross"] for t in trades], dtype=np.float64)
    fees_arr = np.array([t["fees"] for t in trades], dtype=np.float64)
    net_arr = np.array([t["net"] for t in trades], dtype=np.float64)
    ts_arr = np.array([t["ts_ns"] for t in trades], dtype=np.int64)

    n_trades = len(trades)
    overall = summarize_trades(gross_arr, fees_arr, net_arr)
    mtm_divergence = round(abs(net_pnl_mtm - overall["net_pnl"]), 6)

    # One-sided t-test: H0: mean(gross) <= 0 vs H1: mean(gross) > 0
    if n_trades >= 2:
        mean_gross = float(gross_arr.mean())
        std_gross = float(gross_arr.std(ddof=1))
        se_gross = std_gross / math.sqrt(n_trades)
        t_stat = mean_gross / se_gross if se_gross > 0 else 0.0
        p_value_one_sided = float(stats.t.sf(t_stat, df=n_trades - 1))

        # 95% Bootstrap CI (10,000 resamples, seed=42)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_trades, size=(n_bootstrap, n_trades))
        boot_means = gross_arr[idx].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    else:
        mean_gross, std_gross, se_gross, t_stat, p_value_one_sided = 0.0, 0.0, 0.0, 0.0, 1.0
        ci_low, ci_high = 0.0, 0.0

    # Annual split: Year 1 (2024-10-01 .. 2025-09-30 23:59:59 UTC) vs Year 2 (2025-10-01 .. 2026-09-30)
    # 2025-10-01 00:00:00 UTC in ns
    split_ns = 1759276800_000_000_000
    y1_mask = ts_arr < split_ns
    y2_mask = ts_arr >= split_ns
    year1 = summarize_trades(gross_arr[y1_mask], fees_arr[y1_mask], net_arr[y1_mask])
    year2 = summarize_trades(gross_arr[y2_mask], fees_arr[y2_mask], net_arr[y2_mask])

    # 4 Hard Gate conditions
    cond1_trades = n_trades >= 300
    cond2_gross = overall["gross_pnl"] > 0.0
    cond3_sig = (t_stat >= 1.96) and (p_value_one_sided < 0.025) and (float(ci_low) > 0.0)
    cond4_annual = (year1["gross_pnl"] > 0.0) and (year2["gross_pnl"] > 0.0)
    hard_gate_passed = bool(cond1_trades and cond2_gross and cond3_sig and cond4_annual)

    result = {
        "run_id": run_id,
        "symbol": symbol,
        "n_trials_dsr": n_trials,
        "exit_reason_counts": exit_counts,
        "total_fills": len(fills_rows),
        "overall": overall,
        "net_pnl_mtm": net_pnl_mtm,
        "mtm_realized_divergence": mtm_divergence,
        "max_drawdown_bps_mtm": max_dd_bps,
        "sharpe_annualized": base_report["sharpe_annualized"],
        "sortino_annualized": base_report["sortino_annualized"],
        "deflated_sharpe_ratio": base_report["deflated_sharpe_ratio"],
        "sample_size_T": base_report["sample_size_T"],
        "significance_gross_per_trade": {
            "mean_gross_per_trade": round(mean_gross, 6),
            "std_gross_per_trade": round(std_gross, 6),
            "se_gross_per_trade": round(se_gross, 6),
            "t_stat_one_sided": round(t_stat, 4),
            "p_value_one_sided": round(p_value_one_sided, 6),
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_seed": seed,
            "bootstrap_ci95_low": round(float(ci_low), 6),
            "bootstrap_ci95_high": round(float(ci_high), 6),
        },
        "annual_stability": {
            "year1_2024_10_to_2025_09": year1,
            "year2_2025_10_to_2026_09": year2,
        },
        "hard_gate": {
            "cond1_trades_ge_300": cond1_trades,
            "cond2_gross_pnl_gt_0": cond2_gross,
            "cond3_tstat_ge_1_96_and_boot_ci_gt_0": cond3_sig,
            "cond4_both_years_gross_gt_0": cond4_annual,
            "PASSED": hard_gate_passed,
        },
    }

    out_file = data_dir / "models" / f"stat_gate_{run_id}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Statistical Significance & Hard Gate Evaluator")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--n-trials", type=int, default=None)
    args = parser.parse_args()

    res = evaluate_hard_gate(
        run_id=args.run_id,
        symbol=args.symbol,
        config_dir=Path(args.config_dir),
        data_dir=Path(args.data_dir),
        n_trials=args.n_trials,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
