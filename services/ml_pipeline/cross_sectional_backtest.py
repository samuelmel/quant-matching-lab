#!/usr/bin/env python3
"""
Cross-Sectional Market-Neutral Long/Short Matrix Backtester (OKX 28-Perpetual Universe).

Key features:
  - Point-in-Time eligibility: >= 30 days prior history AND Top 20 in trailing 30d USDT volume
  - Dollar-neutral Long/Short (<= 1.0x Long + <= 1.0x Short, max 20% weight per asset via inv-vol weighting)
  - Turnover Buffer (hysteresis): enters Top 5 / Bottom 5, exits only if outside Top 8 / Bottom 8
  - Full 8H Funding Rate accounting on BOTH Long and Short legs
  - Two cost regimes: Taker (5 bps fee + 5 bps slip/side) vs. Maker (2 bps fee + 2 bps slip/side)
  - Two classic factors: Momentum 14d vs. Short-Term Reversion 3d
  - Strict OOS Vault Guard: blocks end_date >= 2025-07-01 unless --unlock-oos is passed
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from scipy.stats import norm

DAY_NS = 24 * 3600 * 1_000_000_000
OOS_LOCK_DATE = dt.date(2025, 7, 1)
BARS_PER_YEAR_1D = 365.0
EULER_GAMMA = 0.5772156649015329


@dataclass(frozen=True)
class CrossSectionalConfig:
    factor: str = "momentum_14d"    # "momentum_14d" or "reversion_3d"
    initial_equity: float = 10_000.0
    top_n: int = 5
    buffer_n: int = 8
    top_liquid_k: int = 20
    min_history_days: int = 30
    vol_lookback: int = 20
    gross_leverage: float = 2.0         # 2.0x = 1.0x Long / 1.0x Short; 1.0x = 0.5x Long / 0.5x Short
    max_weight_per_asset: float = 0.20  # max weight per asset (e.g. 0.20 for 2.0x gross, 0.10 for 1.0x gross)
    rebal_days: int = 1                 # rebalance cadence in calendar days (1, 3, 7)
    fee_rate_per_side: float = 0.0005   # Taker 5 bps | Maker 2 bps
    slip_rate_per_side: float = 0.0005  # Taker 5 bps | Maker 2 bps


def make_cs_config(
    factor: str,
    cost_mode: str,
    gross_leverage: float = 2.0,
    max_weight_per_asset: float = 0.20,
    rebal_days: int = 1,
) -> CrossSectionalConfig:
    if cost_mode == "taker":
        return CrossSectionalConfig(
            factor=factor,
            gross_leverage=gross_leverage,
            max_weight_per_asset=max_weight_per_asset,
            rebal_days=rebal_days,
            fee_rate_per_side=0.0005,
            slip_rate_per_side=0.0005,
        )
    if cost_mode == "maker":
        return CrossSectionalConfig(
            factor=factor,
            gross_leverage=gross_leverage,
            max_weight_per_asset=max_weight_per_asset,
            rebal_days=rebal_days,
            fee_rate_per_side=0.0002,
            slip_rate_per_side=0.0002,
        )
    raise ValueError(f"Unknown cost_mode: {cost_mode}")


def _inv_vol_leg_weights(selected: List[str], vols: Dict[str, float], max_w: float, leg_budget: float = 1.0) -> Dict[str, float]:
    if not selected or leg_budget <= 0:
        return {}
    inv = {s: 1.0 / max(vols[s], 1e-6) for s in selected}
    tot = sum(inv.values())
    w = {s: min(max_w, leg_budget * (inv[s] / tot)) for s in selected}
    return w


def run_cross_sectional_backtest(
    candles_1d: Dict[str, pl.DataFrame],
    funding_8h: Dict[str, pl.DataFrame],
    start_date: dt.date,
    end_date: dt.date,
    cfg: CrossSectionalConfig,
    run_id: str,
    unlock_oos: bool = False,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    if end_date >= OOS_LOCK_DATE and not unlock_oos:
        raise ValueError(
            f"OOS VAULT GUARD: end_date={end_date} >= {OOS_LOCK_DATE}. Pass --unlock-oos explicitly only when authorized."
        )

    eval_start_ns = int(dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp() * 1e9)
    eval_end_excl_ns = int(
        (dt.datetime(end_date.year, end_date.month, end_date.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1e9
    )

    symbols = sorted(candles_1d.keys())
    n_syms = len(symbols)
    sym_to_col = {s: i for i, s in enumerate(symbols)}

    # Build aligned date axis covering warmup + eval strictly < eval_end_excl_ns
    all_ts_set = set()
    for sym in symbols:
        df = candles_1d[sym].filter(pl.col("ts_open_ns") < eval_end_excl_ns)
        for t in df["ts_open_ns"].to_list():
            all_ts_set.add(int(t))
    dates = np.array(sorted(all_ts_set), dtype=np.int64)
    n_days = len(dates)
    ts_to_row = {int(t): i for i, t in enumerate(dates)}

    # Matrices (n_days x n_syms)
    open_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    close_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    volq_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    fund_m = np.zeros((n_days, n_syms), dtype=np.float64)

    for sym in symbols:
        j = sym_to_col[sym]
        df = candles_1d[sym].filter(pl.col("ts_open_ns") < eval_end_excl_ns).sort("ts_open_ns")
        for t, o, c, vq in zip(df["ts_open_ns"].to_list(), df["open"].to_list(), df["close"].to_list(), df["vol_quote"].to_list()):
            r = ts_to_row.get(int(t))
            if r is not None:
                open_m[r, j] = float(o)
                close_m[r, j] = float(c)
                volq_m[r, j] = float(vq)

        fdf = funding_8h.get(sym)
        if fdf is not None and fdf.height > 0:
            fdf_f = fdf.filter(pl.col("ts_funding_ns") < eval_end_excl_ns)
            for tf, fr in zip(fdf_f["ts_funding_ns"].to_list(), fdf_f["funding_rate"].to_list()):
                day_open = (int(tf) // DAY_NS) * DAY_NS
                r = ts_to_row.get(day_open)
                if r is not None:
                    fund_m[r, j] += float(fr)

    # Precompute causal rolling stats per asset (valid strictly using data <= t)
    ret1_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    ret1_m[1:, :] = (close_m[1:, :] / close_m[:-1, :]) - 1.0

    # Trailing 20d return volatility (std) and 30d mean volume and history count
    vol20_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    liq30_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    hist_cnt_m = np.zeros((n_days, n_syms), dtype=np.int32)
    score_m = np.full((n_days, n_syms), np.nan, dtype=np.float64)

    lookback_f = 14 if cfg.factor == "momentum_14d" else 3
    sign_f = 1.0 if cfg.factor == "momentum_14d" else -1.0

    for j in range(n_syms):
        valid_c = ~np.isnan(close_m[:, j])
        hist_cnt_m[:, j] = np.cumsum(valid_c)
        for t in range(n_days):
            if t >= cfg.vol_lookback:
                w = ret1_m[t - cfg.vol_lookback + 1 : t + 1, j]
                if np.all(~np.isnan(w)):
                    vol20_m[t, j] = float(np.std(w, ddof=1))
            if t >= cfg.min_history_days - 1:
                vw = volq_m[t - cfg.min_history_days + 1 : t + 1, j]
                if np.all(~np.isnan(vw)):
                    liq30_m[t, j] = float(np.mean(vw))
            if t >= lookback_f and not np.isnan(close_m[t, j]) and not np.isnan(close_m[t - lookback_f, j]) and close_m[t - lookback_f, j] > 0:
                score_m[t, j] = sign_f * (close_m[t, j] / close_m[t - lookback_f, j] - 1.0)

    # Simulation loop over eval days:
    # Weights decided at close of day t-1 are executed at open of day t and held through close of day t.
    eval_indices = [i for i, t in enumerate(dates) if int(t) >= eval_start_ns]
    equity = cfg.initial_equity
    peak_equity = cfg.initial_equity
    curr_weights = np.zeros(n_syms, dtype=np.float64)  # signed weights (+ Long, - Short)
    curr_longs: set[str] = set()
    curr_shorts: set[str] = set()

    total_gross_price_pnl = 0.0
    total_funding_pnl = 0.0
    total_cost_usd = 0.0
    total_turnover_notional = 0.0
    eq_rows: List[Tuple] = []

    cost_per_side = cfg.fee_rate_per_side + cfg.slip_rate_per_side

    leg_budget = cfg.gross_leverage / 2.0
    rebal_every = max(1, int(cfg.rebal_days))

    for step_idx, idx_t in enumerate(eval_indices):
        ts_open = int(dates[idx_t])
        ts_close = ts_open + DAY_NS
        prev_t = idx_t - 1

        # 1. Decide target weights strictly from prev_t on rebalance days (zero lookahead!)
        is_rebal_day = (step_idx % rebal_every) == 0
        if not is_rebal_day:
            target_weights = curr_weights.copy()
        else:
            target_weights = np.zeros(n_syms, dtype=np.float64)
            if prev_t >= 0:
                # Eligible assets at prev_t: >= min_history_days, valid score & vol20 & liq30, valid open/close on idx_t
                elig_liq: List[Tuple[float, str]] = []
                for j, sym in enumerate(symbols):
                    if (
                        hist_cnt_m[prev_t, j] >= cfg.min_history_days
                        and not np.isnan(liq30_m[prev_t, j])
                        and not np.isnan(score_m[prev_t, j])
                        and not np.isnan(vol20_m[prev_t, j])
                        and vol20_m[prev_t, j] > 1e-6
                        and not np.isnan(open_m[idx_t, j])
                        and not np.isnan(close_m[idx_t, j])
                        and open_m[idx_t, j] > 0
                    ):
                        elig_liq.append((liq30_m[prev_t, j], sym))

                # Point-in-Time Top K liquid universe
                elig_liq.sort(key=lambda x: (-x[0], x[1]))
                top_k_syms = [s for _, s in elig_liq[: cfg.top_liquid_k]]

                if len(top_k_syms) >= 2 * cfg.top_n:
                    scored = [(score_m[prev_t, sym_to_col[s]], s) for s in top_k_syms]
                    scored.sort(key=lambda x: (-x[0], x[1]))
                    ranked_desc = [s for _, s in scored]
                    ranked_asc = list(reversed(ranked_desc))

                    top_buffer_set = set(ranked_desc[: cfg.buffer_n])
                    bot_buffer_set = set(ranked_asc[: cfg.buffer_n])

                    # Hysteresis: keep existing Longs inside Top buffer_n, fill remaining from Top ranked_desc
                    next_longs = [s for s in ranked_desc if s in curr_longs and s in top_buffer_set][: cfg.top_n]
                    for s in ranked_desc:
                        if len(next_longs) >= cfg.top_n:
                            break
                        if s not in next_longs:
                            next_longs.append(s)

                    # Hysteresis: keep existing Shorts inside Bottom buffer_n (excluding next_longs), fill from Bottom
                    long_set = set(next_longs)
                    next_shorts = [s for s in ranked_asc if s in curr_shorts and s in bot_buffer_set and s not in long_set][: cfg.top_n]
                    for s in ranked_asc:
                        if len(next_shorts) >= cfg.top_n:
                            break
                        if s not in next_shorts and s not in long_set:
                            next_shorts.append(s)

                    vols = {s: vol20_m[prev_t, sym_to_col[s]] for s in next_longs + next_shorts}
                    w_long = _inv_vol_leg_weights(next_longs, vols, cfg.max_weight_per_asset, leg_budget=leg_budget)
                    w_short = _inv_vol_leg_weights(next_shorts, vols, cfg.max_weight_per_asset, leg_budget=leg_budget)

                    # Strict dollar-neutrality: match total long & short leg weights
                    sum_l = sum(w_long.values())
                    sum_s = sum(w_short.values())
                    leg_scale = min(sum_l, sum_s)
                    if leg_scale > 0:
                        for s, wv in w_long.items():
                            target_weights[sym_to_col[s]] = +(wv * (leg_scale / sum_l))
                        for s, wv in w_short.items():
                            target_weights[sym_to_col[s]] = -(wv * (leg_scale / sum_s))

                    curr_longs = set(next_longs)
                    curr_shorts = set(next_shorts)
                else:
                    curr_longs.clear()
                    curr_shorts.clear()

        # 2. Execute rebalance delta at open[idx_t]
        delta_w = np.abs(target_weights - curr_weights)
        day_turnover_frac = float(np.sum(delta_w))
        day_turnover_usd = equity * day_turnover_frac
        day_cost_usd = day_turnover_usd * cost_per_side

        # 3. Realize day idx_t price return (open -> close) + 8H funding settlements on target_weights
        day_price_pnl = 0.0
        day_fund_pnl = 0.0
        drifted_weights = np.zeros(n_syms, dtype=np.float64)

        for j in range(n_syms):
            w = target_weights[j]
            if w == 0.0:
                continue
            o_px = open_m[idx_t, j]
            c_px = close_m[idx_t, j]
            if np.isnan(o_px) or np.isnan(c_px) or o_px <= 0:
                continue
            r_j = (c_px / o_px) - 1.0
            notional_j = equity * w
            day_price_pnl += notional_j * r_j
            # Funding: Long (w > 0) pays positive funding (-), Short (w < 0) receives positive funding (+)
            day_fund_pnl += -(equity * w) * fund_m[idx_t, j]
            drifted_weights[j] = w * (1.0 + r_j)

        new_equity = equity + day_price_pnl + day_fund_pnl - day_cost_usd
        # Normalize drifted weights to new equity for next day's exact delta turnover
        if new_equity > 0:
            curr_weights = drifted_weights * (equity / new_equity)
        else:
            curr_weights = np.zeros(n_syms, dtype=np.float64)

        equity = max(0.0, new_equity)
        if equity > peak_equity:
            peak_equity = equity
        dd_pct = 100.0 * max(0.0, peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0

        total_gross_price_pnl += day_price_pnl
        total_funding_pnl += day_fund_pnl
        total_cost_usd += day_cost_usd
        total_turnover_notional += day_turnover_usd

        gross_lev = float(np.sum(np.abs(target_weights)))
        net_lev = float(np.sum(target_weights))
        eq_rows.append(
            (
                run_id,
                ts_close,
                equity,
                day_price_pnl,
                day_fund_pnl,
                day_cost_usd,
                day_turnover_frac,
                gross_lev,
                net_lev,
                dd_pct,
            )
        )

    eq_df = pl.DataFrame(
        eq_rows,
        schema={
            "run_id": pl.Utf8,
            "ts_ns": pl.Int64,
            "total_equity": pl.Float64,
            "day_price_pnl": pl.Float64,
            "day_funding_pnl": pl.Float64,
            "day_cost_usd": pl.Float64,
            "day_turnover_frac": pl.Float64,
            "gross_leverage": pl.Float64,
            "net_leverage": pl.Float64,
            "drawdown_pct": pl.Float64,
        },
        orient="row",
    )

    meta = {
        "total_gross_price_pnl_usd": round(total_gross_price_pnl, 2),
        "total_funding_pnl_usd": round(total_funding_pnl, 2),
        "total_cost_usd": round(total_cost_usd, 2),
        "avg_monthly_turnover_pct": round(float(eq_df["day_turnover_frac"].mean() * 30.0 * 100.0), 1) if eq_df.height > 0 else 0.0,
        "survivorship_bias_note": "OKX public REST does not serve delisted swap symbols; point-in-time Top-20 30d volume filter mitigates but does not eliminate survivorship bias.",
    }
    return eq_df, meta


def compute_dsr_1d(returns: np.ndarray, n_trials: int) -> Dict[str, float]:
    T = len(returns)
    if T < 5:
        return {"sharpe_annualized": 0.0, "sortino_annualized": 0.0, "deflated_sharpe_ratio": 0.0}
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1))
    sr_bar = mean_r / std_r if std_r > 0 else 0.0
    sr_ann = sr_bar * math.sqrt(BARS_PER_YEAR_1D)
    down = returns[returns < 0.0]
    down_std = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 0.0
    sortino = (mean_r / down_std) * math.sqrt(BARS_PER_YEAR_1D) if down_std > 0 else 0.0

    if std_r > 0:
        z = (returns - mean_r) / std_r
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        skew, kurt = 0.0, 3.0

    n_eff = max(1, int(n_trials))
    sr0 = (
        0.0
        if n_eff <= 1
        else math.sqrt(1.0 / T)
        * ((1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_eff) + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
    )
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2)))
    dsr = float(norm.cdf(((sr_bar - sr0) * math.sqrt(max(1, T - 1))) / denom))
    return {
        "sharpe_annualized": round(sr_ann, 4),
        "sortino_annualized": round(sortino, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
    }


def evaluate_cs_run(
    eq_df: pl.DataFrame,
    meta: Dict[str, Any],
    n_trials: int,
    v1_eq_path: Path,
    initial_equity: float = 10_000.0,
) -> Dict[str, Any]:
    eq_ts = eq_df["ts_ns"].to_numpy()
    eq_val = eq_df["total_equity"].to_numpy()
    dd_arr = eq_df["drawdown_pct"].to_numpy()

    final_eq = float(eq_val[-1]) if len(eq_val) > 0 else initial_equity
    tot_ret_pct = (final_eq / initial_equity - 1.0) * 100.0
    years = max(1e-6, len(eq_val) / 365.25)
    cagr_pct = ((final_eq / initial_equity) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 else -100.0
    max_dd_pct = float(dd_arr.max()) if len(dd_arr) > 0 else 0.0
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 0 else 0.0

    rets = np.diff(np.concatenate(([initial_equity], eq_val))) / np.maximum(np.concatenate(([initial_equity], eq_val[:-1])), 1e-9)
    dsr_stats = compute_dsr_1d(rets, n_trials)

    is_oos_window = len(eq_ts) > 0 and int(eq_ts[0]) >= int(dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc).timestamp() * 1e9)
    if is_oos_window:
        periods = [
            ("2025-H2", dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc), dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)),
            ("2026-H1", dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc)),
            ("2026-H2", dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc), dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc)),
        ]
    else:
        periods = [
            ("2022", dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)),
            ("2023", dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)),
            ("2024", dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)),
            ("2025-H1", dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc)),
        ]
    annual: Dict[str, Any] = {}
    prev_eq = initial_equity
    for label, d_s, d_e in periods:
        s_ns, e_ns = int(d_s.timestamp() * 1e9), int(d_e.timestamp() * 1e9)
        mask = (eq_ts >= s_ns) & (eq_ts < e_ns)
        sub = eq_val[mask]
        if len(sub) > 0:
            p_end = float(sub[-1])
            p_ret = (p_end / prev_eq - 1.0) * 100.0
            peaks = np.maximum.accumulate(np.concatenate(([prev_eq], sub)))
            p_dd = float(np.max(100.0 * (peaks[1:] - sub) / np.maximum(peaks[1:], 1e-9)))
            prev_eq = p_end
        else:
            p_ret, p_dd = 0.0, 0.0
        annual[label] = {"return_pct": round(p_ret, 2), "max_dd_pct": round(p_dd, 2)}

    # Correlation with v1
    corr_v1 = None
    if v1_eq_path.exists():
        v1 = (
            pl.read_parquet(v1_eq_path)
            .with_columns(pl.from_epoch(pl.col("ts_ns"), time_unit="ns").dt.strftime("%Y-%m-%d").alias("day"))
            .group_by("day", maintain_order=True)
            .agg(pl.col("total_equity").last().alias("v1_eq"))
        )
        cs = (
            eq_df.with_columns(pl.from_epoch(pl.col("ts_ns"), time_unit="ns").dt.strftime("%Y-%m-%d").alias("day"))
            .group_by("day", maintain_order=True)
            .agg(pl.col("total_equity").last().alias("cs_eq"))
        )
        j = v1.join(cs, on="day", how="inner").sort("day")
        if j.height >= 10:
            r1 = np.diff(j["v1_eq"].to_numpy()) / np.maximum(j["v1_eq"].to_numpy()[:-1], 1e-9)
            r2 = np.diff(j["cs_eq"].to_numpy()) / np.maximum(j["cs_eq"].to_numpy()[:-1], 1e-9)
            if np.std(r1) > 0 and np.std(r2) > 0:
                corr_v1 = round(float(np.corrcoef(r1, r2)[0, 1]), 4)

    return {
        "n_trials_dsr": n_trials,
        "final_equity_usd": round(final_eq, 2),
        "net_pnl_mtm_usd": round(final_eq - initial_equity, 2),
        "total_return_pct": round(tot_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "calmar_ratio": round(calmar, 4),
        **dsr_stats,
        "corr_with_v1": corr_v1,
        "annual_breakdown": annual,
        **meta,
    }


def load_cs_universe(data_dir: Path) -> Tuple[Dict[str, pl.DataFrame], Dict[str, pl.DataFrame]]:
    c_root = data_dir / "raw" / "cs_candles_1d"
    f_root = data_dir / "raw" / "cs_funding_8h"
    candles: Dict[str, pl.DataFrame] = {}
    funding: Dict[str, pl.DataFrame] = {}
    for p in sorted(c_root.glob("symbol=*/candles_1d.parquet")):
        sym = p.parent.name.replace("symbol=", "")
        candles[sym] = pl.read_parquet(p)
        fp = f_root / f"symbol={sym}" / "funding_8h.parquet"
        if fp.exists():
            funding[sym] = pl.read_parquet(fp)
    return candles, funding


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-Sectional Market-Neutral L/S Backtester")
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2025-06-30")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--factors", default="momentum_14d,reversion_3d")
    parser.add_argument("--gross-leverage", type=float, default=2.0)
    parser.add_argument("--max-weight", type=float, default=0.20)
    parser.add_argument("--rebal-days", default="1", help="Comma-separated rebalance cadences, e.g. 1,3,7")
    parser.add_argument("--output-json", default="data/models/cross_sectional_dev_report.json")
    parser.add_argument("--unlock-oos", action="store_true")
    parser.add_argument("--no-increment-trials", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    data_dir = Path(args.data_dir)
    tc_path = data_dir / "models" / "trials_counter.json"
    n_trials = int(json.loads(tc_path.read_text()).get("n_trials", 1)) if tc_path.exists() else 1

    candles, funding = load_cs_universe(data_dir)
    is_oos = d0 >= OOS_LOCK_DATE
    v1_eq_path = (
        data_dir / "results" / "run_id=oos_spot1d_n20_t40" / "equity_curve.parquet"
        if is_oos
        else data_dir / "results" / "run_id=dev_spot1d_n20_t40" / "equity_curve.parquet"
    )

    factors = [f.strip() for f in args.factors.split(",") if f.strip()]
    rebal_list = [int(x.strip()) for x in args.rebal_days.split(",") if x.strip()]
    prefix = "oos" if is_oos else "dev"

    out: Dict[str, Any] = {
        "universe_size": len(candles),
        "window": f"{d0}..{d1}",
        "gross_leverage": args.gross_leverage,
        "max_weight_per_asset": args.max_weight,
        "runs": {},
    }
    for factor in factors:
        for rb in rebal_list:
            for cost_mode in ["taker", "maker"]:
                if not args.no_increment_trials:
                    n_trials += 1
                    tc_path.parent.mkdir(parents=True, exist_ok=True)
                    tc_path.write_text(json.dumps({"n_trials": n_trials}, indent=2) + "\n")
                cfg = make_cs_config(
                    factor,
                    cost_mode,
                    gross_leverage=args.gross_leverage,
                    max_weight_per_asset=args.max_weight,
                    rebal_days=rb,
                )
                rid = f"{prefix}_cs_{factor}_g{int(round(args.gross_leverage * 10))}_rb{rb}_{cost_mode}"
                eq_df, meta = run_cross_sectional_backtest(
                    candles, funding, d0, d1, cfg, run_id=rid, unlock_oos=args.unlock_oos
                )
                res_dir = data_dir / "results" / f"run_id={rid}"
                res_dir.mkdir(parents=True, exist_ok=True)
                eq_df.write_parquet(res_dir / "equity_curve.parquet", compression="zstd")
                out["runs"][f"{factor}_rb{rb}_{cost_mode}"] = evaluate_cs_run(eq_df, meta, n_trials, v1_eq_path)

    out_file = Path(args.output_json)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
