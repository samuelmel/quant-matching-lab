"""Test12_ConcatenatedDSR: validates concatenated multi-day OOS DSR, persistent trials_counter.json,
and strict 4-rule Champion vs Challenger promotion gate (< 50 fills rejected, DSR < 0.95 rejected).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_challenger import evaluate_promotion_gate
from report import generate_concatenated_oos_report, get_and_increment_trials_counter


def test_concatenated_dsr_and_promotion_gate() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    config_dir = repo_root / "config"

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        models_dir = data_dir / "models"

        # 1. Persistent trials_counter.json increments cleanly
        n1 = get_and_increment_trials_counter(models_dir, increment=True)
        n2 = get_and_increment_trials_counter(models_dir, increment=True)
        assert n1 == 1 and n2 == 2
        assert json.loads((models_dir / "trials_counter.json").read_text())["n_trials"] == 2

        # 2. Build 2 synthetic OOS days of fills + equity_curve with steady positive returns
        rng = np.random.default_rng(7)
        quote_scale = 100_000_000
        base_ts = 1_766_534_400_000_000_000

        run_ids = ["oos_day1", "oos_day2"]
        for d_idx, rid in enumerate(run_ids):
            rdir = data_dir / "results" / f"run_id={rid}"
            rdir.mkdir(parents=True, exist_ok=True)

            # 30 fills per day -> 60 total fills (>= 50)
            fills_rows = [
                (
                    rid,
                    base_ts + d_idx * 86_400_000_000_000 + i * 1_000_000_000,
                    base_ts + d_idx * 86_400_000_000_000 + i * 1_000_000_000,
                    base_ts + d_idx * 86_400_000_000_000 + i * 1_000_000_000,
                    base_ts + d_idx * 86_400_000_000_000 + i * 1_000_000_000,
                    i + 1,
                    "ETHUSDT_PERP",
                    0,
                    1,
                    "TP" if i % 2 == 1 else "ENTRY",
                    0,
                    3000 * quote_scale,
                    10_000_000,
                    int(0.05 * quote_scale),
                    int(0.50 * quote_scale) if i % 2 == 1 else int(-0.05 * quote_scale),
                    0.0,
                )
                for i in range(30)
            ]
            pl.DataFrame(
                fills_rows,
                schema={
                    "run_id": pl.String,
                    "ts_decision_ns": pl.Int64,
                    "ts_release_ns": pl.Int64,
                    "ts_execution_ns": pl.Int64,
                    "ts_ack_visible_ns": pl.Int64,
                    "order_id": pl.UInt64,
                    "symbol": pl.String,
                    "side": pl.UInt8,
                    "order_type": pl.UInt8,
                    "exit_reason": pl.String,
                    "liquidity_flag": pl.UInt8,
                    "fill_price_raw": pl.Int64,
                    "fill_qty_raw": pl.Int64,
                    "fee_quote_raw": pl.Int64,
                    "realized_pnl_quote_raw": pl.Int64,
                    "slippage_bps": pl.Float32,
                },
                orient="row",
            ).write_parquet(rdir / "fills.parquet")

            # 64 bars per day -> 128 concatenated samples
            eq = 10_000.0
            eq_rows = []
            for b in range(64):
                eq += float(0.8 + rng.normal(0, 0.25))
                eq_rows.append((
                    rid,
                    base_ts + d_idx * 86_400_000_000_000 + b * 1_200_000_000_000,
                    "ETHUSDT_PERP",
                    0,
                    0,
                    3000 * quote_scale,
                    0,
                    0,
                    int(eq * quote_scale),
                    0,
                ))
            pl.DataFrame(
                eq_rows,
                schema={
                    "run_id": pl.String,
                    "ts_ns": pl.Int64,
                    "symbol": pl.String,
                    "net_position_raw": pl.Int64,
                    "avg_entry_price_raw": pl.Int64,
                    "mark_price_raw": pl.Int64,
                    "realized_pnl_quote_raw": pl.Int64,
                    "unrealized_pnl_quote_raw": pl.Int64,
                    "total_equity_quote_raw": pl.Int64,
                    "drawdown_bps": pl.Int32,
                },
                orient="row",
            ).write_parquet(rdir / "equity_curve.parquet")

        rep = generate_concatenated_oos_report(
            run_ids=run_ids,
            symbol="ETHUSDT_PERP",
            config_dir=config_dir,
            data_dir=data_dir,
            increment_counter=False,
            print_json=False,
        )

        # Concatenated across both days: 60 fills, 126 bar-to-bar returns, n_trials read from counter (=2)
        assert rep["total_fills"] == 60
        assert rep["sample_size_T"] == 126
        assert rep["n_trials_dsr"] == 2
        assert rep["deflated_sharpe_ratio"] >= 0.95

        # Gate passes when >= 50 fills, Net PnL > 0, DSR >= 0.95, MaxDD <= 300
        ok, _ = evaluate_promotion_gate(rep, None, min_fills=50, min_dsr=0.95, max_dd_bps=300)
        assert ok is True

        # Gate MUST reject when total_fills < 50
        small_rep = dict(rep, total_fills=49)
        ok_small, reason_small = evaluate_promotion_gate(small_rep, None, min_fills=50, min_dsr=0.95, max_dd_bps=300)
        assert ok_small is False and "Total Fills" in reason_small

        # Gate MUST reject when DSR < 0.95
        low_dsr = dict(rep, deflated_sharpe_ratio=0.80)
        ok_dsr, reason_dsr = evaluate_promotion_gate(low_dsr, None, min_fills=50, min_dsr=0.95, max_dd_bps=300)
        assert ok_dsr is False and "DSR" in reason_dsr

    print("[Test12_ConcatenatedDSR] PASSED")


if __name__ == "__main__":
    test_concatenated_dsr_and_promotion_gate()
