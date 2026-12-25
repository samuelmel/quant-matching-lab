#!/usr/bin/env python3
"""
DuckDB Portfolio Analytics, Concentration Test, Annual/Asset Breakdown,
3x3 Parameter Neighborhood Robustness Matrix, and Hard Gate Evaluator
for the Multi-Asset 4H Trend Following Strategy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
from scipy.stats import norm

from trend_portfolio_backtester import (
    DEFAULT_BASKET,
    BacktestConfig,
    load_basket_data,
    run_portfolio_backtest,
    save_backtest_results,
)

BARS_PER_YEAR_4H = 6.0 * 365.0  # 2190 4H bars/year (crypto 24/7)
BARS_PER_YEAR_1D = 365.0        # 365 1D bars/year (crypto 24/7)
EULER_GAMMA = 0.5772156649015329


def compute_dsr_from_returns(returns: np.ndarray, n_trials: int, bars_per_year: float = BARS_PER_YEAR_4H) -> Dict[str, float]:
    T = len(returns)
    if T < 5:
        return {
            "sample_size_T": T,
            "sharpe_per_bar": 0.0,
            "sharpe_annualized": 0.0,
            "sortino_annualized": 0.0,
            "deflated_sharpe_ratio": 0.0,
            "sr0_expected_max_null": 0.0,
        }

    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1))
    sr_bar = mean_r / std_r if std_r > 0.0 else 0.0
    sr_ann = sr_bar * math.sqrt(bars_per_year)

    downside = returns[returns < 0.0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino_ann = (mean_r / down_std) * math.sqrt(bars_per_year) if down_std > 0.0 else 0.0

    # Skewness and non-excess kurtosis (normal = 3)
    if std_r > 0.0:
        z = (returns - mean_r) / std_r
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        skew, kurt = 0.0, 3.0

    # Expected maximum spurious Sharpe under null (Bailey & Lopez de Prado 2014)
    n_eff = max(1, int(n_trials))
    if n_eff <= 1:
        sr0 = 0.0
    else:
        v_sr = 1.0 / float(T)
        term1 = (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_eff)
        term2 = EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_eff * math.e))
        sr0 = math.sqrt(v_sr) * (term1 + term2)

    denom_inner = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2)
    denom = math.sqrt(max(1e-12, denom_inner))
    z_dsr = ((sr_bar - sr0) * math.sqrt(max(1, T - 1))) / denom
    dsr = float(norm.cdf(z_dsr))

    return {
        "sample_size_T": int(T),
        "sharpe_per_bar": round(sr_bar, 6),
        "sharpe_annualized": round(sr_ann, 4),
        "sortino_annualized": round(sortino_ann, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
        "sr0_expected_max_null": round(sr0, 6),
    }


def calc_pf(vals: np.ndarray) -> float:
    gains = float(vals[vals > 0.0].sum())
    losses = float(-vals[vals < 0.0].sum())
    if losses <= 0.0:
        return float("inf") if gains > 0.0 else 0.0
    return gains / losses


def evaluate_run_duckdb(
    run_id: str,
    data_dir: Path,
    n_trials: int,
    initial_equity: float = 10_000.0,
    bars_per_year: float = BARS_PER_YEAR_4H,
) -> Dict[str, Any]:
    res_dir = data_dir / "results" / f"run_id={run_id}"
    fills_path = res_dir / "fills.parquet"
    eq_path = res_dir / "equity_curve.parquet"

    con = duckdb.connect()

    # Trade-level summary from STOP_EXIT rows + total entry/exit fees & slippage
    closed = con.execute(
        f"""
        SELECT symbol, side, ts_ns, gross_pnl_usd, net_pnl_usd, funding_accrued_usd
        FROM read_parquet('{fills_path}')
        WHERE event = 'STOP_EXIT'
        ORDER BY ts_ns
        """
    ).fetchall()

    cost_row = con.execute(
        f"""
        SELECT COALESCE(SUM(fee_usd), 0.0) AS total_fees,
               COALESCE(SUM(slippage_usd), 0.0) AS total_slippage,
               COALESCE(SUM(CASE WHEN event='STOP_EXIT' THEN gross_pnl_usd ELSE 0.0 END), 0.0) AS total_gross,
               COALESCE(SUM(CASE WHEN event='STOP_EXIT' THEN funding_accrued_usd ELSE 0.0 END), 0.0) AS total_funding_closed,
               COALESCE(SUM(CASE WHEN event='STOP_EXIT' THEN net_pnl_usd ELSE 0.0 END), 0.0) AS total_net_closed
        FROM read_parquet('{fills_path}')
        """
    ).fetchone()

    eq_rows = con.execute(
        f"""
        SELECT ts_ns, total_equity, realized_equity, unrealized_pnl, drawdown_pct, gross_leverage, portfolio_heat_pct
        FROM read_parquet('{eq_path}')
        ORDER BY ts_ns
        """
    ).fetchall()

    eq_ts = np.array([r[0] for r in eq_rows], dtype=np.int64)
    eq_val = np.array([r[1] for r in eq_rows], dtype=np.float64)
    dd_arr = np.array([r[4] for r in eq_rows], dtype=np.float64)
    lev_arr = np.array([r[5] for r in eq_rows], dtype=np.float64)
    heat_arr = np.array([r[6] for r in eq_rows], dtype=np.float64)

    returns = np.diff(eq_val) / np.maximum(eq_val[:-1], 1e-9) if len(eq_val) >= 2 else np.array([], dtype=np.float64)
    dsr_stats = compute_dsr_from_returns(returns, n_trials, bars_per_year=bars_per_year)

    final_eq = float(eq_val[-1]) if len(eq_val) > 0 else initial_equity
    total_return_pct = (final_eq / initial_equity - 1.0) * 100.0
    years = max(1e-6, (float(eq_ts[-1] - eq_ts[0]) / 1e9) / (365.25 * 86400.0)) if len(eq_ts) >= 2 else 1.0
    cagr_pct = ((final_eq / initial_equity) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 else -100.0
    max_dd_pct = float(dd_arr.max()) if len(dd_arr) > 0 else 0.0
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 0 else 0.0

    net_trades = np.array([r[4] for r in closed], dtype=np.float64)
    n_trades = len(closed)
    wins = net_trades[net_trades > 0.0]
    losses = net_trades[net_trades <= 0.0]
    win_rate_pct = 100.0 * len(wins) / n_trades if n_trades > 0 else 0.0
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    pf_net = calc_pf(net_trades)

    # Concentration test (remove best 1 and top 3 trades)
    sorted_net = np.sort(net_trades)
    ex1 = sorted_net[:-1] if n_trades >= 2 else np.array([], dtype=np.float64)
    ex3 = sorted_net[:-3] if n_trades >= 4 else np.array([], dtype=np.float64)
    conc_ex1_net = float(ex1.sum())
    conc_ex1_pf = calc_pf(ex1)
    conc_ex3_net = float(ex3.sum())
    conc_ex3_pf = calc_pf(ex3)

    # Period breakdown: 2022, 2023, 2024, 2025-H1
    periods = [
        ("2022", dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)),
        ("2023", dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)),
        ("2024", dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)),
        ("2025-H1", dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc)),
    ]
    annual_breakdown: Dict[str, Any] = {}
    positive_periods = 0
    for label, d_s, d_e in periods:
        s_ns = int(d_s.timestamp() * 1e9)
        e_ns = int(d_e.timestamp() * 1e9)
        p_trades = [r for r in closed if s_ns <= r[2] < e_ns]
        p_gross = sum(r[3] for r in p_trades)
        p_fund = sum(r[5] for r in p_trades)
        p_net_arr = np.array([r[4] for r in p_trades], dtype=np.float64)
        p_net = float(p_net_arr.sum())
        p_pf = calc_pf(p_net_arr)

        # Period MTM MaxDD
        mask = (eq_ts >= s_ns) & (eq_ts < e_ns)
        sub_eq = eq_val[mask]
        if len(sub_eq) >= 2:
            peaks = np.maximum.accumulate(sub_eq)
            p_dd = float(np.max(100.0 * (peaks - sub_eq) / np.maximum(peaks, 1e-9)))
            p_mtm_pnl = float(sub_eq[-1] - sub_eq[0])
        else:
            p_dd = 0.0
            p_mtm_pnl = 0.0

        if p_net > 0.0:
            positive_periods += 1
        annual_breakdown[label] = {
            "trades": len(p_trades),
            "gross_pnl": round(p_gross, 2),
            "net_funding": round(p_fund, 2),
            "net_pnl_closed": round(p_net, 2),
            "mtm_pnl": round(p_mtm_pnl, 2),
            "pf_net": round(p_pf, 4),
            "max_dd_pct": round(p_dd, 2),
        }

    # Per-asset breakdown via DuckDB
    asset_rows = con.execute(
        f"""
        SELECT symbol,
               COUNT(*) AS trades,
               ROUND(SUM(gross_pnl_usd), 2) AS gross_pnl,
               ROUND(SUM(funding_accrued_usd), 2) AS net_funding,
               ROUND(SUM(net_pnl_usd), 2) AS net_pnl
        FROM read_parquet('{fills_path}')
        WHERE event = 'STOP_EXIT'
        GROUP BY symbol
        ORDER BY net_pnl DESC
        """
    ).fetchall()
    per_asset = {
        r[0]: {"trades": int(r[1]), "gross_pnl": float(r[2]), "net_funding": float(r[3]), "net_pnl": float(r[4])}
        for r in asset_rows
    }

    return {
        "run_id": run_id,
        "n_trials_dsr": n_trials,
        "closed_trades": n_trades,
        "win_rate_pct": round(win_rate_pct, 2),
        "avg_win_usd": round(avg_win, 2),
        "avg_loss_usd": round(avg_loss, 2),
        "payoff_ratio": round(payoff, 4),
        "profit_factor_net": round(pf_net, 4),
        "gross_pnl_usd": round(float(cost_row[2]), 2),
        "total_fees_usd": round(float(cost_row[0]), 2),
        "total_slippage_usd": round(float(cost_row[1]), 2),
        "net_funding_closed_usd": round(float(cost_row[3]), 2),
        "net_pnl_closed_usd": round(float(cost_row[4]), 2),
        "net_pnl_mtm_usd": round(final_eq - initial_equity, 2),
        "final_equity_usd": round(final_eq, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "calmar_ratio": round(calmar, 4),
        "max_gross_leverage": round(float(lev_arr.max()), 3) if len(lev_arr) > 0 else 0.0,
        "max_portfolio_heat_pct": round(float(heat_arr.max()), 3) if len(heat_arr) > 0 else 0.0,
        **dsr_stats,
        "concentration_test": {
            "ex_best_1_net_pnl": round(conc_ex1_net, 2),
            "ex_best_1_pf": round(conc_ex1_pf, 4),
            "ex_best_3_net_pnl": round(conc_ex3_net, 2),
            "ex_best_3_pf": round(conc_ex3_pf, 4),
        },
        "positive_periods_count": positive_periods,
        "annual_breakdown": annual_breakdown,
        "per_asset_breakdown": per_asset,
    }


def _make_mode_config(mode: str, donchian_n: int, trail_atr: float) -> BacktestConfig:
    if mode == "4h":
        return BacktestConfig(
            timeframe="4H",
            donchian_n=donchian_n,
            ema_len=200,
            atr_len=20,
            init_stop_atr=2.5,
            trail_atr=trail_atr,
            liquidity_lookback_bars=180,
            max_gross_leverage=2.0,
            taker_fee_rate=0.0005,
            allow_short=True,
            enable_funding=True,
        )
    if mode == "perp_1d":
        return BacktestConfig(
            timeframe="1D",
            donchian_n=donchian_n,
            ema_len=50,
            atr_len=14,
            init_stop_atr=2.0,
            trail_atr=trail_atr,
            liquidity_lookback_bars=30,
            max_gross_leverage=2.0,
            taker_fee_rate=0.0005,
            allow_short=True,
            enable_funding=True,
        )
    if mode == "spot_1d_long_only":
        return BacktestConfig(
            timeframe="1D",
            donchian_n=donchian_n,
            ema_len=50,
            atr_len=14,
            init_stop_atr=2.0,
            trail_atr=trail_atr,
            liquidity_lookback_bars=30,
            max_gross_leverage=1.0,
            taker_fee_rate=0.0010,  # OKX Spot VIP 0 real: 10 bps/side
            allow_short=False,
            enable_funding=False,
        )
    raise ValueError(f"Unknown mode: {mode}")


def run_mode_suite(
    mode: str,
    symbols: List[str],
    d0: dt.date,
    d1: dt.date,
    data_dir: Path,
    n_trials: int,
    unlock_oos: bool = False,
) -> Dict[str, Any]:
    tf = "4H" if mode == "4h" else "1D"
    bars_per_year = BARS_PER_YEAR_4H if tf == "4H" else BARS_PER_YEAR_1D
    candles, funding = load_basket_data(symbols, data_dir, timeframe=tf)

    if mode == "4h":
        central_n, central_tr = 60, 3.5
        grid_ns, grid_trails = [48, 60, 72], [3.0, 3.5, 4.0]
        prefix = "dev_trend4h"
    elif mode == "perp_1d":
        central_n, central_tr = 20, 3.0
        grid_ns, grid_trails = [15, 20, 30], [2.5, 3.0, 3.5]
        prefix = "dev_trend1d_perp"
    else:
        central_n, central_tr = 20, 3.0
        grid_ns, grid_trails = [15, 20, 30], [2.5, 3.0, 3.5]
        prefix = "dev_trend1d_spot"

    central_id = f"{prefix}_n{central_n}_t{int(round(central_tr * 10))}"
    central_cfg = _make_mode_config(mode, central_n, central_tr)
    fills_c, eq_c = run_portfolio_backtest(
        candles, funding, d0, d1, central_cfg, run_id=central_id, unlock_oos=unlock_oos
    )
    save_backtest_results(central_id, data_dir, fills_c, eq_c)
    central_rep = evaluate_run_duckdb(
        central_id, data_dir, n_trials=n_trials, initial_equity=central_cfg.initial_equity, bars_per_year=bars_per_year
    )

    matrix: List[Dict[str, Any]] = []
    positive_cells = 0
    for n_val in grid_ns:
        for tr_val in grid_trails:
            rid = f"{prefix}_n{n_val}_t{int(round(tr_val * 10))}"
            if rid == central_id:
                rep = central_rep
            else:
                cfg = _make_mode_config(mode, n_val, tr_val)
                f_df, e_df = run_portfolio_backtest(
                    candles, funding, d0, d1, cfg, run_id=rid, unlock_oos=unlock_oos
                )
                save_backtest_results(rid, data_dir, f_df, e_df)
                rep = evaluate_run_duckdb(
                    rid, data_dir, n_trials=n_trials, initial_equity=cfg.initial_equity, bars_per_year=bars_per_year
                )

            is_pos = rep["net_pnl_mtm_usd"] > 0.0
            if is_pos:
                positive_cells += 1
            matrix.append(
                {
                    "donchian_n": n_val,
                    "trail_atr": tr_val,
                    "trades": rep["closed_trades"],
                    "net_pnl_mtm_usd": rep["net_pnl_mtm_usd"],
                    "profit_factor_net": rep["profit_factor_net"],
                    "max_dd_pct": rep["max_drawdown_pct"],
                    "sharpe_annualized": rep["sharpe_annualized"],
                    "positive": is_pos,
                }
            )

    cond1 = (central_rep["net_pnl_mtm_usd"] > 0.0) and (central_rep["profit_factor_net"] >= 1.25)
    cond2 = (central_rep["positive_periods_count"] >= 3) and (central_rep["concentration_test"]["ex_best_1_net_pnl"] > 0.0)
    cond3 = central_rep["max_drawdown_pct"] <= 25.0
    cond4 = positive_cells >= 7
    hard_gate = {
        "cond1_net_gt_0_and_pf_ge_1_25": cond1,
        "cond2_ge_3_of_4_periods_and_ex_best_1_gt_0": cond2,
        "cond3_max_dd_le_25_pct": cond3,
        "cond4_neighborhood_ge_7_of_9_positive": cond4,
        "positive_neighborhood_cells": positive_cells,
        "PASSED": bool(cond1 and cond2 and cond3 and cond4),
    }

    return {
        "mode": mode,
        "central_report": central_rep,
        "neighborhood_3x3": matrix,
        "hard_gate": hard_gate,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Trend Following Report + 3x3 Neighborhood Robustness Matrix (4H & 1D)")
    parser.add_argument("--mode", choices=["4h", "perp_1d", "spot_1d_long_only", "compare_1d"], default="compare_1d")
    parser.add_argument("--symbols", default=",".join(DEFAULT_BASKET))
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2025-06-30")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--unlock-oos", action="store_true")
    parser.add_argument("--no-increment-trials", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    data_dir = Path(args.data_dir)
    tc_path = data_dir / "models" / "trials_counter.json"
    n_trials = int(json.loads(tc_path.read_text()).get("n_trials", 1)) if tc_path.exists() else 1

    modes_to_run = ["perp_1d", "spot_1d_long_only"] if args.mode == "compare_1d" else [args.mode]
    outputs: Dict[str, Any] = {}

    for m in modes_to_run:
        if not args.no_increment_trials:
            n_trials += 1
            tc_path.parent.mkdir(parents=True, exist_ok=True)
            tc_path.write_text(json.dumps({"n_trials": n_trials}, indent=2) + "\n")
        outputs[m] = run_mode_suite(m, symbols, d0, d1, data_dir, n_trials=n_trials, unlock_oos=args.unlock_oos)

    out_name = "trend1d_compare_dev_report.json" if args.mode == "compare_1d" else f"trend_{args.mode}_dev_report.json"
    out_file = data_dir / "models" / out_name
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(outputs, indent=2) + "\n")
    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
