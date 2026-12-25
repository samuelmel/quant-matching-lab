"""DuckDB analytics report with exact Concatenated OOS Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
and persistent trials counter (data/models/trials_counter.json).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import norm
import yaml


def get_and_increment_trials_counter(models_dir: Path, increment: bool = True) -> int:
    models_dir.mkdir(parents=True, exist_ok=True)
    counter_path = models_dir / "trials_counter.json"
    count = 0
    if counter_path.exists():
        try:
            count = int(json.loads(counter_path.read_text(encoding="utf-8")).get("n_trials", 0))
        except Exception:
            count = 0
    if increment:
        count += 1
        counter_path.write_text(json.dumps({"n_trials": count}, indent=2), encoding="utf-8")
    return max(1, count)


def load_historical_sharpes(models_dir: Path) -> list[float]:
    hist_path = models_dir / "champion_challenger_history.jsonl"
    sharpes: list[float] = []
    if not hist_path.exists():
        return sharpes
    for line in hist_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            sr = obj.get("challenger_oos", {}).get("sharpe_per_bar")
            if sr is not None and math.isfinite(float(sr)):
                sharpes.append(float(sr))
        except Exception:
            continue
    return sharpes


def calc_deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    historical_sharpes: list[float] | None = None,
) -> tuple[float, float, float]:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) over the full concatenated OOS return series.
    Returns (dsr, sr_hat, sr_0).
    Uses non-excess kurtosis (normal = 3.0) and empirical Sharpe variance if >= 5 historical trials exist,
    otherwise conservative fallback V[SR] = 1/T.
    """
    t = len(returns)
    if t < 5:
        return (0.0, 0.0, 0.0)

    std = float(np.std(returns, ddof=1))
    if std <= 1e-12:
        return (0.0, 0.0, 0.0)

    mean = float(np.mean(returns))
    sr_hat = mean / std
    centered = (returns - mean) / std
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))  # non-excess kurtosis (normal = 3.0)

    emc = 0.5772156649
    if n_trials <= 1:
        sr0 = 0.0
    else:
        if historical_sharpes and len(historical_sharpes) >= 5:
            var_sr = max(float(np.var(historical_sharpes, ddof=1)), 1.0 / t)
        else:
            var_sr = 1.0 / t
        z_max = (1.0 - emc) * norm.ppf(1.0 - 1.0 / n_trials) + emc * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = math.sqrt(var_sr) * z_max

    denom_sq = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat**2)
    if denom_sq <= 1e-12:
        return (0.0, sr_hat, sr0)

    z = ((sr_hat - sr0) * math.sqrt(t - 1.0)) / math.sqrt(denom_sq)
    return (float(norm.cdf(z)), sr_hat, sr0)


def generate_concatenated_oos_report(
    run_ids: list[str],
    symbol: str,
    config_dir: Path,
    data_dir: Path,
    n_trials: int | None = None,
    increment_counter: bool = False,
    print_json: bool = True,
) -> dict:
    """
    Concatenates all fills.parquet and equity_curve.parquet across all OOS run_ids
    in strict chronological order via DuckDB and computes exact Concatenated DSR.
    """
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        inst_cfg = yaml.safe_load(f)["instruments"][symbol]
    quote_scale = float(inst_cfg["quote_scale"])

    models_dir = data_dir / "models"
    effective_n_trials = n_trials if n_trials is not None else get_and_increment_trials_counter(models_dir, increment=increment_counter)
    hist_sharpes = load_historical_sharpes(models_dir)

    fills_files = [str(data_dir / "results" / f"run_id={rid}" / "fills.parquet") for rid in run_ids]
    eq_files = [str(data_dir / "results" / f"run_id={rid}" / "equity_curve.parquet") for rid in run_ids]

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
        FROM read_parquet({fills_files})
        """
    ).fetchone()

    exit_counts = dict(
        con.execute(
            f"""
            SELECT exit_reason, COUNT(*) AS cnt
            FROM read_parquet({fills_files})
            GROUP BY exit_reason
            ORDER BY exit_reason
            """
        ).fetchall()
    )

    # Concatenate equity curves chronologically across all OOS days, adjusting cumulative baseline per day
    eq_rows = con.execute(
        f"""
        SELECT run_id, ts_ns, total_equity_quote_raw / {quote_scale} AS equity, drawdown_bps
        FROM read_parquet({eq_files})
        ORDER BY ts_ns
        """
    ).fetchall()

    # Stitch continuous equity series across daily replays (each day resets initial equity to initial_equity_units)
    bar_returns: list[float] = []
    max_dd_bps = 0
    if eq_rows:
        cum_equity = eq_rows[0][2]
        peak_equity = cum_equity
        prev_run = eq_rows[0][0]
        prev_day_eq = eq_rows[0][2]

        for rid, _ts, day_eq, day_dd in eq_rows[1:]:
            if rid != prev_run:
                prev_run = rid
                prev_day_eq = day_eq
                continue
            delta = day_eq - prev_day_eq
            prev_day_eq = day_eq
            prev_cum = cum_equity
            cum_equity += delta
            if prev_cum > 0:
                bar_returns.append(delta / prev_cum)
            if cum_equity > peak_equity:
                peak_equity = cum_equity
            elif peak_equity > 0:
                dd_bps = int(math.ceil((peak_equity - cum_equity) / peak_equity * 10_000.0))
                if dd_bps > max_dd_bps:
                    max_dd_bps = dd_bps
            if int(day_dd) > max_dd_bps:
                max_dd_bps = int(day_dd)

    rets = np.array(bar_returns, dtype=np.float64)
    if len(rets) >= 5:
        dsr, sr_bar, sr0 = calc_deflated_sharpe_ratio(rets, n_trials=effective_n_trials, historical_sharpes=hist_sharpes)
        mean_ret = float(np.mean(rets))
        std_ret = float(np.std(rets, ddof=1))
        downside = rets[rets < 0]
        downside_std = float(np.std(downside, ddof=1)) if len(downside) >= 2 else 0.0
    else:
        dsr = sr_bar = sr0 = mean_ret = std_ret = downside_std = 0.0

    total_fills, gross_pnl, total_fees, net_pnl, avg_slip, maker_pct, taker_pct, win_rate, gross_wins, gross_losses = fills_stats
    profit_factor = float(gross_wins / gross_losses) if gross_losses > 0 else (float("inf") if gross_wins > 0 else 0.0)

    # Annualize assuming ~64 DollarBars/day * 365 days = 23,360 bars/year
    ann_factor = math.sqrt(64 * 365)
    sharpe_ann = float((mean_ret / std_ret) * ann_factor) if std_ret > 0 else 0.0
    sortino_ann = float((mean_ret / downside_std) * ann_factor) if downside_std > 0 else 0.0

    report = {
        "run_ids": run_ids,
        "symbol": symbol,
        "sample_size_T": int(len(rets)),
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
        "sharpe_per_bar": round(float(sr_bar), 6),
        "sharpe_annualized": round(sharpe_ann, 4),
        "sortino_annualized": round(sortino_ann, 4),
        "sr0_expected_max_null": round(float(sr0), 6),
        "deflated_sharpe_ratio": round(float(dsr), 4),
        "n_trials_dsr": int(effective_n_trials),
        "exit_reason_counts": exit_counts,
    }

    if print_json:
        print(json.dumps(report, indent=2))
    return report


def generate_report(
    run_id: str,
    symbol: str,
    config_dir: Path,
    data_dir: Path,
    n_trials: int | None = None,
    print_json: bool = True,
) -> dict:
    return generate_concatenated_oos_report(
        run_ids=[run_id],
        symbol=symbol,
        config_dir=config_dir,
        data_dir=data_dir,
        n_trials=n_trials,
        increment_counter=False,
        print_json=print_json,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DuckDB Concatenated OOS Report + Deflated Sharpe Ratio")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-ids", default=None, help="Comma-separated OOS run IDs to concatenate")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    parser.add_argument("--n-trials", type=int, default=None)
    args = parser.parse_args()

    ids = [r.strip() for r in args.run_ids.split(",") if r.strip()] if args.run_ids else ([args.run_id] if args.run_id else [])
    if not ids:
        raise ValueError("Provide --run-id or --run-ids")

    generate_concatenated_oos_report(
        run_ids=ids,
        symbol=args.symbol,
        config_dir=Path(args.config_dir),
        data_dir=Path(args.data_dir),
        n_trials=args.n_trials,
        increment_counter=False,
    )


if __name__ == "__main__":
    main()
