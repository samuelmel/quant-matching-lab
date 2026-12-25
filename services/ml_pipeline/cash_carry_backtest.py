#!/usr/bin/env python3
"""
Delta-Neutral Cash & Carry / Funding Rate Arbitrage Backtester (OKX 8-Asset Universe).

Features:
  - 50% Spot Long + 50% USDT Collateral Short 1x Perp (effective 1x short leverage)
  - Real Spot vs. Perp Basis risk modeled at every 8H mark-to-market step
  - Margin / Liquidation Guard: automatic rebalance if perp rallies >= +80% vs entry
  - Realistic 4-leg execution costs: Conservative (Taker) vs. Optimized (Maker)
  - Strict OOS Vault Guard: blocks end_date >= 2025-07-01 unless --unlock-oos is passed
  - Correlation & Idle-Cash Combined Portfolio analysis against frozen v1 (dev_spot1d_n20_t40)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from scipy.stats import norm

DEFAULT_BASKET = [
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "BNB-USDT-SWAP",
    "XRP-USDT-SWAP",
    "LINK-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "DOGE-USDT-SWAP",
]

OOS_LOCK_DATE = dt.date(2025, 7, 1)
EIGHT_HOURS_NS = 8 * 3600 * 1_000_000_000
BARS_PER_YEAR_8H = 3.0 * 365.0  # 1095 8H settlements/year
EULER_GAMMA = 0.5772156649015329


@dataclass(frozen=True)
class CashCarryConfig:
    initial_equity: float = 10_000.0
    max_asset_weight: float = 0.25      # Max 25% of equity per coin (50% Spot + 50% Perp margin)
    max_positions: int = 4              # Up to 4 simultaneous coins
    ma_window_8h: int = 21              # 7-day rolling mean of 8H funding rate (21 periods)
    threshold_in_ann_pct: float = 12.0  # Enter when 7d mean annualized funding > 12%
    threshold_out_ann_pct: float = 2.0  # Exit when 7d mean annualized funding < 2%
    spot_fee_rate: float = 0.0010       # Taker: 10 bps | Maker: 8 bps
    perp_fee_rate: float = 0.0005       # Taker: 5 bps  | Maker: 2 bps
    spot_slippage_rate: float = 0.0005  # Taker: 5 bps  | Maker: 2 bps
    perp_slippage_rate: float = 0.0005  # Taker: 5 bps  | Maker: 2 bps
    margin_rebalance_rally_pct: float = 0.80  # Rebalance short leg if perp rallies >= +80%


def make_cost_config(mode: str) -> CashCarryConfig:
    if mode == "taker":
        return CashCarryConfig(
            spot_fee_rate=0.0010,
            perp_fee_rate=0.0005,
            spot_slippage_rate=0.0005,
            perp_slippage_rate=0.0005,
        )
    if mode == "maker":
        return CashCarryConfig(
            spot_fee_rate=0.0008,
            perp_fee_rate=0.0002,
            spot_slippage_rate=0.0002,
            perp_slippage_rate=0.0002,
        )
    raise ValueError(f"Unknown cost mode: {mode}")


@dataclass
class OpenCarryPosition:
    symbol: str
    qty: float
    capital_allocated: float
    spot_entry_ref: float
    perp_entry_ref: float
    entry_fee_usd: float
    entry_slip_usd: float
    funding_accrued_usd: float
    entry_ts_ns: int


def compute_causal_funding_ma(df: pl.DataFrame, ma_window: int) -> Dict[str, np.ndarray]:
    ts = df["ts_ns"].to_numpy()
    spot = df["spot_price"].to_numpy().astype(np.float64)
    perp = df["perp_price"].to_numpy().astype(np.float64)
    basis = df["basis"].to_numpy().astype(np.float64)
    fr = df["funding_rate"].to_numpy().astype(np.float64)

    n = len(fr)
    ann_fr = fr * BARS_PER_YEAR_8H * 100.0
    ma_ann = np.full(n, np.nan, dtype=np.float64)
    if n >= ma_window:
        csum = np.concatenate(([0.0], np.cumsum(ann_fr)))
        ma_ann[ma_window - 1 :] = (csum[ma_window:] - csum[: n - ma_window + 1]) / float(ma_window)

    return {
        "ts_ns": ts,
        "spot": spot,
        "perp": perp,
        "basis": basis,
        "fr": fr,
        "ma_ann": ma_ann,
    }


def run_cash_carry_backtest(
    basis_by_symbol: Dict[str, pl.DataFrame],
    start_date: dt.date,
    end_date: dt.date,
    cfg: CashCarryConfig,
    run_id: str,
    unlock_oos: bool = False,
) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[str, Any]]:
    if end_date >= OOS_LOCK_DATE and not unlock_oos:
        raise ValueError(
            f"OOS VAULT GUARD: end_date={end_date} >= {OOS_LOCK_DATE}. Pass --unlock-oos explicitly only when authorized."
        )

    eval_start_ns = int(dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp() * 1e9)
    eval_end_excl_ns = int(
        (dt.datetime(end_date.year, end_date.month, end_date.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1e9
    )

    symbols = sorted(basis_by_symbol.keys())
    ind_map: Dict[str, Dict[str, np.ndarray]] = {}
    ts_to_idx: Dict[str, Dict[int, int]] = {}
    all_ts_set = set()

    for sym in symbols:
        df = basis_by_symbol[sym].filter(pl.col("ts_ns") < eval_end_excl_ns).sort("ts_ns")
        if df.height == 0:
            continue
        ind = compute_causal_funding_ma(df, cfg.ma_window_8h)
        ind_map[sym] = ind
        lookup: Dict[int, int] = {}
        for idx, t in enumerate(ind["ts_ns"]):
            ti = int(t)
            lookup[ti] = idx
            if ti >= eval_start_ns:
                all_ts_set.add(ti)
        ts_to_idx[sym] = lookup

    timeline = sorted(all_ts_set)
    realized_equity = cfg.initial_equity
    peak_equity = cfg.initial_equity
    open_positions: Dict[str, OpenCarryPosition] = {}
    last_spot: Dict[str, float] = {}
    last_perp: Dict[str, float] = {}

    total_funding_usd = 0.0
    total_basis_realized_usd = 0.0
    total_fees_usd = 0.0
    total_slippage_usd = 0.0
    rebalance_count = 0
    rebalance_cost_usd = 0.0

    fills_rows: List[Tuple] = []
    eq_rows: List[Tuple] = []

    def _close_position(sym: str, pos: OpenCarryPosition, ts_ns: int, s_px: float, p_px: float, reason: str) -> None:
        nonlocal realized_equity, total_basis_realized_usd, total_fees_usd, total_slippage_usd
        # Exit 2 legs: Sell Spot (slip down) + Buy-to-Close Short Perp (slip up)
        exit_fee = (pos.qty * s_px * (1.0 - cfg.spot_slippage_rate)) * cfg.spot_fee_rate + (
            pos.qty * p_px * (1.0 + cfg.perp_slippage_rate)
        ) * cfg.perp_fee_rate
        exit_slip = pos.qty * (s_px * cfg.spot_slippage_rate + p_px * cfg.perp_slippage_rate)

        # Ideal price-only basis PnL (delta cancels out: +qty*(s_px - s_ent) + qty*(p_ent - p_px))
        basis_pnl = pos.qty * ((s_px - pos.spot_entry_ref) + (pos.perp_entry_ref - p_px))
        realized_equity += basis_pnl - exit_fee - exit_slip

        total_basis_realized_usd += basis_pnl
        total_fees_usd += exit_fee
        total_slippage_usd += exit_slip

        net_trade_pnl = pos.funding_accrued_usd + basis_pnl - (pos.entry_fee_usd + exit_fee) - (pos.entry_slip_usd + exit_slip)
        fills_rows.append(
            (
                run_id,
                sym,
                reason,
                ts_ns,
                pos.qty,
                s_px,
                p_px,
                pos.capital_allocated,
                exit_fee,
                exit_slip,
                pos.funding_accrued_usd,
                basis_pnl,
                net_trade_pnl,
            )
        )

    def _open_position(sym: str, ts_ns: int, s_px: float, p_px: float, cap_alloc: float, event: str) -> OpenCarryPosition:
        nonlocal realized_equity, total_fees_usd, total_slippage_usd
        # 50% Spot + 50% Perp collateral (1x short)
        leg_notional = 0.5 * cap_alloc
        qty = leg_notional / s_px
        entry_fee = (qty * s_px * (1.0 + cfg.spot_slippage_rate)) * cfg.spot_fee_rate + (
            qty * p_px * (1.0 - cfg.perp_slippage_rate)
        ) * cfg.perp_fee_rate
        entry_slip = qty * (s_px * cfg.spot_slippage_rate + p_px * cfg.perp_slippage_rate)

        realized_equity -= entry_fee + entry_slip
        total_fees_usd += entry_fee
        total_slippage_usd += entry_slip

        pos = OpenCarryPosition(
            symbol=sym,
            qty=qty,
            capital_allocated=cap_alloc,
            spot_entry_ref=s_px,
            perp_entry_ref=p_px,
            entry_fee_usd=entry_fee,
            entry_slip_usd=entry_slip,
            funding_accrued_usd=0.0,
            entry_ts_ns=ts_ns,
        )
        fills_rows.append(
            (
                run_id,
                sym,
                event,
                ts_ns,
                qty,
                s_px,
                p_px,
                cap_alloc,
                entry_fee,
                entry_slip,
                0.0,
                0.0,
                -(entry_fee + entry_slip),
            )
        )
        return pos

    for ts_ns in timeline:
        # 1. Accrue 8H funding for positions that were ALREADY open prior to ts_ns (zero lookahead!)
        for sym, pos in list(open_positions.items()):
            idx = ts_to_idx[sym].get(ts_ns)
            if idx is None:
                continue
            ind = ind_map[sym]
            s_px = float(ind["spot"][idx])
            p_px = float(ind["perp"][idx])
            fr = float(ind["fr"][idx])
            last_spot[sym] = s_px
            last_perp[sym] = p_px

            # Short Perp receives positive funding, pays negative funding
            fund_cf = (pos.qty * p_px) * fr
            realized_equity += fund_cf
            pos.funding_accrued_usd += fund_cf
            total_funding_usd += fund_cf

            # Margin / Liquidation Guard: if perp rallied >= +80% from entry, rebalance delta-neutral legs
            if p_px >= pos.perp_entry_ref * (1.0 + cfg.margin_rebalance_rally_pct):
                pre_cost = total_fees_usd + total_slippage_usd
                _close_position(sym, pos, ts_ns, s_px, p_px, "MARGIN_REBALANCE_CLOSE")
                new_pos = _open_position(sym, ts_ns, s_px, p_px, pos.capital_allocated, "MARGIN_REBALANCE_OPEN")
                open_positions[sym] = new_pos
                rebalance_count += 1
                rebalance_cost_usd += (total_fees_usd + total_slippage_usd) - pre_cost

        # 2. Evaluate Exits strictly using causal rolling funding MA settled up to ts_ns
        for sym in list(open_positions.keys()):
            idx = ts_to_idx[sym].get(ts_ns)
            if idx is None:
                continue
            ind = ind_map[sym]
            ma_v = float(ind["ma_ann"][idx])
            if not math.isnan(ma_v) and ma_v < cfg.threshold_out_ann_pct:
                pos = open_positions.pop(sym)
                _close_position(sym, pos, ts_ns, float(ind["spot"][idx]), float(ind["perp"][idx]), "EXIT")

        # 3. Evaluate New Entries strictly using causal rolling funding MA settled up to ts_ns
        if len(open_positions) < cfg.max_positions:
            candidates: List[Tuple[float, str, float, float]] = []
            for sym in symbols:
                if sym in open_positions or sym not in ind_map:
                    continue
                idx = ts_to_idx[sym].get(ts_ns)
                if idx is None:
                    continue
                ind = ind_map[sym]
                ma_v = float(ind["ma_ann"][idx])
                if not math.isnan(ma_v) and ma_v > cfg.threshold_in_ann_pct:
                    candidates.append((ma_v, sym, float(ind["spot"][idx]), float(ind["perp"][idx])))

            # Rank by highest annualized funding rate first (tie-break alphabetical)
            candidates.sort(key=lambda x: (-x[0], x[1]))
            for _, sym, s_px, p_px in candidates:
                if len(open_positions) >= cfg.max_positions:
                    break
                # Current MTM equity
                unreal_basis = sum(
                    p.qty * ((last_spot.get(s, p.spot_entry_ref) - p.spot_entry_ref) + (p.perp_entry_ref - last_perp.get(s, p.perp_entry_ref)))
                    for s, p in open_positions.items()
                )
                curr_eq = realized_equity + unreal_basis
                used_cap = sum(p.capital_allocated for p in open_positions.values())
                free_cap = max(0.0, curr_eq - used_cap)
                cap_alloc = min(cfg.max_asset_weight * curr_eq, free_cap)
                if cap_alloc <= 10.0:
                    continue
                last_spot[sym] = s_px
                last_perp[sym] = p_px
                open_positions[sym] = _open_position(sym, ts_ns, s_px, p_px, cap_alloc, "ENTRY")

        # 4. Mark-to-Market equity snapshot at ts_ns
        unreal_basis_now = 0.0
        allocated_cap_now = 0.0
        for sym, pos in open_positions.items():
            s_px = last_spot.get(sym, pos.spot_entry_ref)
            p_px = last_perp.get(sym, pos.perp_entry_ref)
            unreal_basis_now += pos.qty * ((s_px - pos.spot_entry_ref) + (pos.perp_entry_ref - p_px))
            allocated_cap_now += pos.capital_allocated

        total_eq = realized_equity + unreal_basis_now
        if total_eq > peak_equity:
            peak_equity = total_eq
        dd_pct = 100.0 * max(0.0, peak_equity - total_eq) / peak_equity if peak_equity > 0 else 0.0
        exp_pct = 100.0 * allocated_cap_now / total_eq if total_eq > 0 else 0.0

        eq_rows.append(
            (
                run_id,
                ts_ns,
                realized_equity,
                unreal_basis_now,
                total_eq,
                exp_pct,
                len(open_positions),
                dd_pct,
            )
        )

    fills_schema = {
        "run_id": pl.Utf8,
        "symbol": pl.Utf8,
        "event": pl.Utf8,
        "ts_ns": pl.Int64,
        "qty": pl.Float64,
        "spot_price": pl.Float64,
        "perp_price": pl.Float64,
        "capital_allocated": pl.Float64,
        "fee_usd": pl.Float64,
        "slippage_usd": pl.Float64,
        "funding_accrued_usd": pl.Float64,
        "basis_pnl_usd": pl.Float64,
        "net_pnl_usd": pl.Float64,
    }
    eq_schema = {
        "run_id": pl.Utf8,
        "ts_ns": pl.Int64,
        "realized_equity": pl.Float64,
        "unrealized_basis_pnl": pl.Float64,
        "total_equity": pl.Float64,
        "exposure_pct": pl.Float64,
        "open_positions": pl.Int32,
        "drawdown_pct": pl.Float64,
    }
    fills_df = pl.DataFrame(fills_rows, schema=fills_schema, orient="row") if fills_rows else pl.DataFrame(schema=fills_schema)
    eq_df = pl.DataFrame(eq_rows, schema=eq_schema, orient="row") if eq_rows else pl.DataFrame(schema=eq_schema)

    final_unreal_basis = float(eq_df["unrealized_basis_pnl"][-1]) if eq_df.height > 0 else 0.0
    decomp = {
        "total_funding_usd": round(total_funding_usd, 2),
        "total_basis_pnl_usd": round(total_basis_realized_usd + final_unreal_basis, 2),
        "total_fees_usd": round(total_fees_usd, 2),
        "total_slippage_usd": round(total_slippage_usd, 2),
        "rebalance_count": rebalance_count,
        "rebalance_cost_usd": round(rebalance_cost_usd, 2),
    }
    return fills_df, eq_df, decomp


def compute_dsr(returns: np.ndarray, n_trials: int, bars_per_year: float = BARS_PER_YEAR_8H) -> Dict[str, float]:
    T = len(returns)
    if T < 5:
        return {"sharpe_annualized": 0.0, "sortino_annualized": 0.0, "deflated_sharpe_ratio": 0.0}
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1))
    sr_bar = mean_r / std_r if std_r > 0 else 0.0
    sr_ann = sr_bar * math.sqrt(bars_per_year)
    down = returns[returns < 0.0]
    down_std = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 0.0
    sortino_ann = (mean_r / down_std) * math.sqrt(bars_per_year) if down_std > 0 else 0.0

    if std_r > 0:
        z = (returns - mean_r) / std_r
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        skew, kurt = 0.0, 3.0

    n_eff = max(1, int(n_trials))
    if n_eff <= 1:
        sr0 = 0.0
    else:
        v_sr = 1.0 / float(T)
        sr0 = math.sqrt(v_sr) * (
            (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_eff)
            + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_eff * math.e))
        )
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2)))
    dsr = float(norm.cdf(((sr_bar - sr0) * math.sqrt(max(1, T - 1))) / denom))
    return {
        "sharpe_annualized": round(sr_ann, 4),
        "sortino_annualized": round(sortino_ann, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
    }


def evaluate_cash_carry(
    fills_df: pl.DataFrame,
    eq_df: pl.DataFrame,
    decomp: Dict[str, Any],
    n_trials: int,
    initial_equity: float = 10_000.0,
    periods: Optional[List[Tuple[str, dt.datetime, dt.datetime]]] = None,
) -> Dict[str, Any]:
    eq_ts = eq_df["ts_ns"].to_numpy()
    eq_val = eq_df["total_equity"].to_numpy()
    dd_arr = eq_df["drawdown_pct"].to_numpy()
    exp_arr = eq_df["exposure_pct"].to_numpy()
    ub_arr = eq_df["unrealized_basis_pnl"].to_numpy()

    final_eq = float(eq_val[-1]) if len(eq_val) > 0 else initial_equity
    total_ret_pct = (final_eq / initial_equity - 1.0) * 100.0
    years = max(1e-6, (float(eq_ts[-1] - eq_ts[0]) / 1e9) / (365.25 * 86400.0)) if len(eq_ts) >= 2 else 1.0
    cagr_pct = ((final_eq / initial_equity) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 else -100.0
    max_dd_pct = float(dd_arr.max()) if len(dd_arr) > 0 else 0.0
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 0 else 0.0
    avg_exp_pct = float(exp_arr.mean()) if len(exp_arr) > 0 else 0.0

    rets_8h = np.diff(eq_val) / np.maximum(eq_val[:-1], 1e-9) if len(eq_val) >= 2 else np.array([], dtype=np.float64)
    dsr_stats = compute_dsr(rets_8h, n_trials=n_trials, bars_per_year=BARS_PER_YEAR_8H)

    # Monthly regularity
    eq_with_ym = eq_df.with_columns(
        pl.from_epoch(pl.col("ts_ns"), time_unit="ns").dt.strftime("%Y-%m").alias("ym")
    )
    monthly = (
        eq_with_ym.group_by("ym", maintain_order=True)
        .agg(
            pl.col("total_equity").first().alias("eq_first"),
            pl.col("total_equity").last().alias("eq_last"),
        )
        .sort("ym")
    )
    m_rets = []
    prev_eq = initial_equity
    worst_month = ("", 0.0)
    for ym, _, eq_l in monthly.iter_rows():
        r_pct = (eq_l / prev_eq - 1.0) * 100.0
        m_rets.append((ym, round(r_pct, 2)))
        if not worst_month[0] or r_pct < worst_month[1]:
            worst_month = (ym, round(r_pct, 2))
        prev_eq = eq_l
    pct_pos_months = 100.0 * sum(1 for _, r in m_rets if r > 0.0) / max(1, len(m_rets))

    if periods is None:
        periods = [
            ("2022", dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)),
            ("2023", dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)),
            ("2024", dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)),
            ("2025-H1", dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc)),
        ]
    annual: Dict[str, Any] = {}
    prev_p_eq = initial_equity
    for label, d_s, d_e in periods:
        s_ns, e_ns = int(d_s.timestamp() * 1e9), int(d_e.timestamp() * 1e9)
        mask = (eq_ts >= s_ns) & (eq_ts < e_ns)
        sub_eq = eq_val[mask]
        if len(sub_eq) >= 1:
            p_end = float(sub_eq[-1])
            p_ret = (p_end / prev_p_eq - 1.0) * 100.0
            p_pnl = p_end - prev_p_eq
            peaks = np.maximum.accumulate(np.concatenate(([prev_p_eq], sub_eq)))
            p_dd = float(np.max(100.0 * (peaks[1:] - sub_eq) / np.maximum(peaks[1:], 1e-9)))
            prev_p_eq = p_end
        else:
            p_ret, p_pnl, p_dd = 0.0, 0.0, 0.0
        annual[label] = {"net_pnl_usd": round(p_pnl, 2), "return_pct": round(p_ret, 2), "max_dd_pct": round(p_dd, 2)}

    # Per-asset breakdown & turnover
    entries_n = fills_df.filter(pl.col("event") == "ENTRY").height if fills_df.height > 0 else 0
    exits_n = fills_df.filter(pl.col("event") == "EXIT").height if fills_df.height > 0 else 0
    per_asset: Dict[str, Any] = {}
    if fills_df.height > 0:
        for (sym,), g in fills_df.group_by("symbol", maintain_order=True):
            n_ent = g.filter(pl.col("event") == "ENTRY").height
            n_ext = g.filter(pl.col("event") == "EXIT").height
            fund_s = float(g.filter(pl.col("event").is_in(["EXIT", "MARGIN_REBALANCE_CLOSE"]))["funding_accrued_usd"].sum())
            basis_s = float(g.filter(pl.col("event").is_in(["EXIT", "MARGIN_REBALANCE_CLOSE"]))["basis_pnl_usd"].sum())
            fees_s = float(g["fee_usd"].sum())
            slip_s = float(g["slippage_usd"].sum())
            net_s = fund_s + basis_s - fees_s - slip_s
            per_asset[sym] = {
                "entries": n_ent,
                "exits": n_ext,
                "funding_usd": round(fund_s, 2),
                "basis_usd": round(basis_s, 2),
                "costs_usd": round(fees_s + slip_s, 2),
                "net_closed_usd": round(net_s, 2),
            }

    return {
        "n_trials_dsr": n_trials,
        "final_equity_usd": round(final_eq, 2),
        "net_pnl_mtm_usd": round(final_eq - initial_equity, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "calmar_ratio": round(calmar, 4),
        "avg_exposure_pct": round(avg_exp_pct, 2),
        "min_unrealized_basis_usd": round(float(ub_arr.min()), 2) if len(ub_arr) > 0 else 0.0,
        "max_unrealized_basis_usd": round(float(ub_arr.max()), 2) if len(ub_arr) > 0 else 0.0,
        **dsr_stats,
        "monthly_regularity": {
            "total_months": len(m_rets),
            "pct_positive_months": round(pct_pos_months, 2),
            "worst_month": {"month": worst_month[0], "return_pct": worst_month[1]},
        },
        "pnl_decomposition": decomp,
        "turnover": {"entries": entries_n, "exits": exits_n},
        "period_breakdown": annual,
        "per_asset_breakdown": dict(sorted(per_asset.items(), key=lambda kv: kv[1]["net_closed_usd"], reverse=True)),
    }


def evaluate_correlation_and_combined_with_v1(
    cc_eq_df: pl.DataFrame,
    v1_eq_path: Path,
    initial_equity: float = 10_000.0,
) -> Dict[str, Any]:
    if not v1_eq_path.exists():
        return {"error": f"v1 equity_curve not found at {v1_eq_path}"}

    v1_df = (
        pl.read_parquet(v1_eq_path)
        .with_columns(pl.from_epoch(pl.col("ts_ns"), time_unit="ns").dt.strftime("%Y-%m-%d").alias("day"))
        .group_by("day", maintain_order=True)
        .agg(
            pl.col("total_equity").last().alias("v1_eq"),
            pl.col("gross_leverage").last().alias("v1_lev"),
        )
        .sort("day")
    )
    cc_df = (
        cc_eq_df.with_columns(pl.from_epoch(pl.col("ts_ns"), time_unit="ns").dt.strftime("%Y-%m-%d").alias("day"))
        .group_by("day", maintain_order=True)
        .agg(pl.col("total_equity").last().alias("cc_eq"))
        .sort("day")
    )

    joined = v1_df.join(cc_df, on="day", how="inner").sort("day")
    v1_eq = joined["v1_eq"].to_numpy()
    v1_lev = joined["v1_lev"].to_numpy()
    cc_eq = joined["cc_eq"].to_numpy()

    v1_ret = np.diff(v1_eq) / np.maximum(v1_eq[:-1], 1e-9)
    cc_ret = np.diff(cc_eq) / np.maximum(cc_eq[:-1], 1e-9)
    corr = float(np.corrcoef(v1_ret, cc_ret)[0, 1]) if np.std(v1_ret) > 0 and np.std(cc_ret) > 0 else 0.0

    # Combined portfolio: v1 gets full signal allocation, Cash & Carry uses strictly v1's idle cash (1 - v1_lev)
    idle_frac = np.clip(1.0 - v1_lev[:-1], 0.0, 1.0)
    comb_ret = v1_ret + idle_frac * cc_ret
    comb_eq = np.empty(len(v1_eq), dtype=np.float64)
    comb_eq[0] = initial_equity
    for i in range(len(comb_ret)):
        comb_eq[i + 1] = comb_eq[i] * (1.0 + comb_ret[i])

    def _stats(eq_arr: np.ndarray, rets: np.ndarray) -> Dict[str, float]:
        tot_ret = (eq_arr[-1] / initial_equity - 1.0) * 100.0
        yrs = max(1e-6, len(rets) / 365.25)
        cagr = ((eq_arr[-1] / initial_equity) ** (1.0 / yrs) - 1.0) * 100.0
        peaks = np.maximum.accumulate(eq_arr)
        mdd = float(np.max(100.0 * (peaks - eq_arr) / np.maximum(peaks, 1e-9)))
        sr = (float(np.mean(rets)) / float(np.std(rets, ddof=1))) * math.sqrt(365.0) if np.std(rets, ddof=1) > 0 else 0.0
        down = rets[rets < 0.0]
        down_std = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 0.0
        sortino = (float(np.mean(rets)) / down_std) * math.sqrt(365.0) if down_std > 0 else 0.0
        return {
            "final_equity_usd": round(float(eq_arr[-1]), 2),
            "total_return_pct": round(tot_ret, 2),
            "cagr_pct": round(cagr, 2),
            "max_drawdown_pct": round(mdd, 2),
            "sharpe_annualized": round(sr, 4),
            "sortino_annualized": round(sortino, 4),
            "calmar_ratio": round(cagr / mdd, 4) if mdd > 0 else 0.0,
        }

    return {
        "aligned_days": int(len(v1_eq)),
        "daily_return_correlation_v1_vs_cc": round(corr, 4),
        "avg_v1_idle_cash_pct": round(float(idle_frac.mean() * 100.0), 2),
        "v1_standalone": _stats(v1_eq, v1_ret),
        "combined_v1_plus_idle_cc": _stats(comb_eq, comb_ret),
    }


def load_basis_basket(symbols: List[str], data_dir: Path) -> Dict[str, pl.DataFrame]:
    out: Dict[str, pl.DataFrame] = {}
    for sym in symbols:
        p = data_dir / "raw" / "funding_basis_8h" / f"symbol={sym}" / "basis_8h.parquet"
        if p.exists():
            out[sym] = pl.read_parquet(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="OKX Delta-Neutral Cash & Carry Backtester (Dev & OOS Single-Shot)")
    parser.add_argument("--symbols", default=",".join(DEFAULT_BASKET))
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2025-06-30")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--unlock-oos", action="store_true")
    parser.add_argument("--no-increment-trials", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    is_oos = d0 >= OOS_LOCK_DATE
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    data_dir = Path(args.data_dir)
    tc_path = data_dir / "models" / "trials_counter.json"
    n_trials = int(json.loads(tc_path.read_text()).get("n_trials", 1)) if tc_path.exists() else 1

    basis_map = load_basis_basket(symbols, data_dir)
    v1_run = "oos_spot1d_n20_t40" if is_oos else "dev_spot1d_n20_t40"
    v1_eq_path = data_dir / "results" / f"run_id={v1_run}" / "equity_curve.parquet"
    periods = (
        [
            ("2025-H2", dt.datetime(2025, 7, 1, tzinfo=dt.timezone.utc), dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)),
            ("2026-H1", dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc)),
            ("2026-H2", dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc), dt.datetime(2026, 12, 24, tzinfo=dt.timezone.utc)),
        ]
        if is_oos
        else None
    )

    prefix = "oos" if is_oos else "dev"
    results: Dict[str, Any] = {}
    for mode in ["taker", "maker"]:
        if not args.no_increment_trials:
            n_trials += 1
            tc_path.parent.mkdir(parents=True, exist_ok=True)
            tc_path.write_text(json.dumps({"n_trials": n_trials}, indent=2) + "\n")

        cfg = make_cost_config(mode)
        rid = f"{prefix}_cash_carry_{mode}_ma21_in12_out2"
        f_df, e_df, decomp = run_cash_carry_backtest(basis_map, d0, d1, cfg, run_id=rid, unlock_oos=args.unlock_oos)

        out_dir = data_dir / "results" / f"run_id={rid}"
        out_dir.mkdir(parents=True, exist_ok=True)
        f_df.write_parquet(out_dir / "fills.parquet", compression="zstd")
        e_df.write_parquet(out_dir / "equity_curve.parquet", compression="zstd")

        rep = evaluate_cash_carry(f_df, e_df, decomp, n_trials=n_trials, initial_equity=cfg.initial_equity, periods=periods)
        corr_comb = evaluate_correlation_and_combined_with_v1(e_df, v1_eq_path, initial_equity=cfg.initial_equity)
        results[mode] = {"run_id": rid, "report": rep, "v1_correlation_and_combined": corr_comb}

    out_file = data_dir / "models" / f"cash_carry_{prefix}_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
