"""DuckDB analytics report combining fills.parquet, equity_curve.parquet, and Deflated Sharpe Ratio (DSR)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import norm
import yaml


def calc_deflated_sharpe_ratio(returns: np.ndarray, n_trials: int = 10) -> float:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
    Probability that the observed Sharpe ratio exceeds the expected maximum Sharpe
    under the null hypothesis after accounting for skewness, kurtosis, and n_trials.
    """
    t = len(returns)
    if t < 5:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= 0.0:
        return 0.0

    mean = float(np.mean(returns))
    sr = mean / std
    centered = (returns - mean) / std
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))

    # Expected max Sharpe under N independent trials (Euler-Mascheroni approximation)
    emc = 0.5772156649
    if n_trials <= 1:
        sr0 = 0.0
    else:
        sr0 = (1.0 - emc) * norm.ppf(1.0 - 1.0 / n_trials) + emc * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = sr0 / math.sqrt(max(1.0, t - 1.0))

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2)
    if denom_sq <= 1e-12:
        return 0.0

    z = ((sr - sr0) * math.sqrt(t - 1.0)) / math.sqrt(denom_sq)
    return float(norm.cdf(z))


def generate_report(
    run_id: str,
    symbol: str,
    config_dir: Path,
    data_dir: Path,
    n_trials: int = 10,
    print_json: bool = True,
) -> dict:
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        inst_cfg = yaml.safe_load(f)["instruments"][symbol]
    quote_scale = float(inst_cfg["quote_scale"])

    run_dir = data_dir / "results" / f"run_id={run_id}"
    fills_path = run_dir / "fills.parquet"
    eq_path = run_dir / "equity_curve.parquet"

    con = duckdb.connect(":memory:")

    fills_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_fills,
            COALESCE(SUM(realized_pnl_quote_raw + fee_quote_raw), 0) / {quote_scale} AS gross_pnl,
            COALESCE(SUM(fee_quote_raw), 0) / {quote_scale} AS total_fees,
            COALESCE(SUM(realized_pnl_quote_raw), 0) / {quote_scale} AS net_pnl,
            COALESCE(AVG(slippage_bps), 0) AS avg_slippage_bps,
            COALESCE(100.0 * SUM(CASE WHEN liquidity_flag = 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 0) AS maker_pct,
            COALESCE(100.0 * SUM(CASE WHEN liquidity_flag = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 0) AS taker_pct,
            COALESCE(100.0 * SUM(CASE WHEN exit_reason != 'ENTRY' AND realized_pnl_quote_raw > 0 THEN 1 ELSE 0 END)
                / NULLIF(SUM(CASE WHEN exit_reason != 'ENTRY' THEN 1 ELSE 0 END), 0), 0) AS win_rate_pct,
            COALESCE(SUM(CASE WHEN exit_reason != 'ENTRY' AND realized_pnl_quote_raw > 0 THEN realized_pnl_quote_raw ELSE 0 END), 0) AS gross_wins,
            COALESCE(ABS(SUM(CASE WHEN exit_reason != 'ENTRY' AND realized_pnl_quote_raw < 0 THEN realized_pnl_quote_raw ELSE 0 END)), 0) AS gross_losses
        FROM read_parquet('{fills_path}')
        """
    ).fetchone()

    exit_counts = dict(
        con.execute(
            f"""
            SELECT exit_reason, COUNT(*) AS cnt
            FROM read_parquet('{fills_path}')
            GROUP BY exit_reason
            ORDER BY exit_reason
            """
        ).fetchall()
    )

    eq_rows = con.execute(
        f"""
        SELECT total_equity_quote_raw / {quote_scale} AS equity, drawdown_bps
        FROM read_parquet('{eq_path}')
        ORDER BY ts_ns
        """
    ).fetchall()

    equities = np.array([r[0] for r in eq_rows], dtype=np.float64)
    drawdowns = [int(r[1]) for r in eq_rows]
    max_dd_bps = max(drawdowns) if drawdowns else 0

    if len(equities) >= 2:
        prev = equities[:-1]
        rets = np.where(prev > 0, (equities[1:] - prev) / prev, 0.0)
        mean_ret = float(np.mean(rets))
        std_ret = float(np.std(rets, ddof=1))
        downside = rets[rets < 0]
        downside_std = float(np.std(downside, ddof=1)) if len(downside) >= 2 else 0.0
        dsr = calc_deflated_sharpe_ratio(rets, n_trials=n_trials)
    else:
        mean_ret = std_ret = downside_std = dsr = 0.0

    total_fills, gross_pnl, total_fees, net_pnl, avg_slip, maker_pct, taker_pct, win_rate, gross_wins, gross_losses = fills_stats

    profit_factor = float(gross_wins / gross_losses) if gross_losses > 0 else (float("inf") if gross_wins > 0 else 0.0)
    ann_factor = math.sqrt(365 * 24 * 3600)
    sharpe = float((mean_ret / std_ret) * ann_factor) if std_ret > 0 else 0.0
    sortino = float((mean_ret / downside_std) * ann_factor) if downside_std > 0 else 0.0

    report = {
        "run_id": run_id,
        "symbol": symbol,
        "total_fills": int(total_fills),
        "gross_pnl": round(float(gross_pnl), 6),
        "total_fees": round(float(total_fees), 6),
        "net_pnl": round(float(net_pnl), 6),
        "avg_slippage_bps": round(float(avg_slip), 4),
        "maker_pct": round(float(maker_pct), 2),
        "taker_pct": round(float(taker_pct), 2),
        "win_rate_pct": round(float(win_rate), 2),
        "profit_factor": round(profit_factor, 4) if math.isfinite(profit_factor) else "inf",
        "max_drawdown_bps_mtm": int(max_dd_bps),
        "sharpe_annualized": round(sharpe, 4),
        "sortino_annualized": round(sortino, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
        "n_trials_dsr": n_trials,
        "exit_reason_counts": exit_counts,
    }

    if print_json:
        print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DuckDB Quant Report + Deflated Sharpe Ratio")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    parser.add_argument("--n-trials", type=int, default=10)
    args = parser.parse_args()

    generate_report(
        run_id=args.run_id,
        symbol=args.symbol,
        config_dir=Path(args.config_dir),
        data_dir=Path(args.data_dir),
        n_trials=args.n_trials,
    )


if __name__ == "__main__":
    main()
