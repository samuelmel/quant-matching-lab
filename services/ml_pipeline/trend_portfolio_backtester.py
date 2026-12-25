#!/usr/bin/env python3
"""
Multi-Asset 4H Trend Following Portfolio Backtester (OKX Perpetuals).

Strategy: Donchian Channel Breakout + EMA-200 Trend Filter + Chandelier Trailing Stop
          + Volatility Sizing + Dynamic 30d Liquidity Filter + 8H Funding Settlement.

Zero ML, strictly causal, bar-by-bar chronological portfolio simulation with shared equity,
per-asset 35% cap, 2.0x gross leverage cap, and 4.0% portfolio heat cap.

OOS Vault Guard:
  Refuses end_date >= 2025-07-01 unless unlock_oos=True (--unlock-oos).
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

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
FOUR_HOURS_NS = 4 * 3600 * 1_000_000_000
DAY_NS = 24 * 3600 * 1_000_000_000


@dataclass(frozen=True)
class BacktestConfig:
    timeframe: str = "4H"               # "4H" or "1D"
    donchian_n: int = 60
    ema_len: int = 200
    atr_len: int = 20
    init_stop_atr: float = 2.5
    trail_atr: float = 3.5
    initial_equity: float = 10_000.0
    risk_per_trade_pct: float = 0.0075
    max_asset_weight: float = 0.35
    max_gross_leverage: float = 2.0
    max_portfolio_heat_pct: float = 0.04
    min_daily_vol_usd: float = 50_000_000.0
    liquidity_lookback_bars: int = 180  # 180 for 4H (30d), 30 for 1D (30d)
    taker_fee_rate: float = 0.0005      # 5 bps Perp VIP 0, 10 bps Spot VIP 0
    entry_slippage_rate: float = 0.0005 # 5 bps
    exit_slippage_rate: float = 0.0010  # 10 bps
    allow_short: bool = True
    enable_funding: bool = True


def resample_4h_to_1d(df_4h: pl.DataFrame) -> pl.DataFrame:
    """
    Causally resamples 4H UTC candles into 1D UTC candles (00:00..23:59:59 UTC).
    Discards any incomplete day with fewer than 6 4H bars to avoid truncated daily candles.
    """
    if df_4h.height == 0:
        return df_4h
    df = df_4h.sort("ts_open_ns").with_columns(
        ((pl.col("ts_open_ns") // DAY_NS) * DAY_NS).alias("day_open_ns")
    )
    daily = (
        df.group_by("day_open_ns", maintain_order=True)
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("vol_base").sum().alias("vol_base"),
            pl.col("vol_quote").sum().alias("vol_quote"),
            pl.len().alias("_cnt"),
        )
        .filter(pl.col("_cnt") == 6)
        .with_columns(
            pl.col("day_open_ns").cast(pl.Int64).alias("ts_open_ns"),
            (pl.col("day_open_ns") + DAY_NS).cast(pl.Int64).alias("ts_close_ns"),
        )
        .select(["ts_open_ns", "ts_close_ns", "open", "high", "low", "close", "vol_base", "vol_quote"])
        .sort("ts_open_ns")
    )
    return daily


@dataclass
class OpenPosition:
    symbol: str
    side: int  # +1 Long, -1 Short
    qty: float
    entry_ref_price: float
    entry_exec_price: float
    stop_price: float
    highest_high: float
    lowest_low: float
    entry_fee_usd: float
    entry_slippage_usd: float
    funding_accrued_usd: float
    entry_ts_ns: int


@dataclass
class PendingSignal:
    symbol: str
    side: int
    atr_signal: float
    breakout_dist_pct: float


def compute_indicators_for_asset(df: pl.DataFrame, cfg: BacktestConfig) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal per-asset indicators using ONLY bars <= t:
      - liq_30d[t]: mean daily volume over strictly past lookback bars [t - L .. t - 1]
      - donchian_high[t]: max(high) over [t - N .. t - 1]
      - donchian_low[t]: min(low) over [t - N .. t - 1]
      - ema[t]: EMA(close, ema_len) up to t (NaN for t < ema_len - 1)
      - atr[t]: Wilder ATR(atr_len) up to t (NaN for t < atr_len)
    """
    n = df.height
    ts_open = df["ts_open_ns"].to_numpy()
    ts_close = df["ts_close_ns"].to_numpy()
    o = df["open"].to_numpy().astype(np.float64)
    h = df["high"].to_numpy().astype(np.float64)
    l = df["low"].to_numpy().astype(np.float64)
    c = df["close"].to_numpy().astype(np.float64)
    vq = df["vol_quote"].to_numpy().astype(np.float64)

    # Strictly past 30d daily volume (t-L .. t-1)
    liq = np.full(n, np.nan, dtype=np.float64)
    L = cfg.liquidity_lookback_bars
    liq_mult = 1.0 if cfg.timeframe.upper() == "1D" else 6.0
    if n > L:
        csum = np.concatenate(([0.0], np.cumsum(vq * liq_mult)))
        liq[L:] = (csum[L:n] - csum[0 : n - L]) / float(L)

    # Strictly past Donchian N (t-N .. t-1)
    dn_high = np.full(n, np.nan, dtype=np.float64)
    dn_low = np.full(n, np.nan, dtype=np.float64)
    N = cfg.donchian_n
    if n > N:
        s_h = pl.Series("h", h).shift(1).rolling_max(N).to_numpy()
        s_l = pl.Series("l", l).shift(1).rolling_min(N).to_numpy()
        dn_high[:] = s_h
        dn_low[:] = s_l

    # Causal EMA
    ema = np.full(n, np.nan, dtype=np.float64)
    E = cfg.ema_len
    if n >= E:
        alpha = 2.0 / (E + 1.0)
        val = float(np.mean(c[:E]))
        ema[E - 1] = val
        for i in range(E, n):
            val = alpha * c[i] + (1.0 - alpha) * val
            ema[i] = val

    # Causal Wilder ATR
    atr = np.full(n, np.nan, dtype=np.float64)
    A = cfg.atr_len
    if n > A:
        tr = np.empty(n, dtype=np.float64)
        tr[0] = h[0] - l[0]
        for i in range(1, n):
            tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        val = float(np.mean(tr[1 : A + 1]))
        atr[A] = val
        for i in range(A + 1, n):
            val = (val * (A - 1) + tr[i]) / float(A)
            atr[i] = val

    return {
        "ts_open": ts_open,
        "ts_close": ts_close,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "liq_30d": liq,
        "dn_high": dn_high,
        "dn_low": dn_low,
        "ema": ema,
        "atr": atr,
    }


def run_portfolio_backtest(
    candles_by_symbol: Dict[str, pl.DataFrame],
    funding_by_symbol: Dict[str, pl.DataFrame],
    start_date: dt.date,
    end_date: dt.date,
    cfg: BacktestConfig,
    run_id: str,
    unlock_oos: bool = False,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Runs chronological bar-by-bar multi-asset Trend Following portfolio backtest.
    Returns (fills_df, equity_curve_df).
    """
    if end_date >= OOS_LOCK_DATE and not unlock_oos:
        raise ValueError(
            f"OOS VAULT GUARD: end_date={end_date} >= {OOS_LOCK_DATE}. Pass --unlock-oos explicitly only when authorized."
        )

    bar_duration_ns = DAY_NS if cfg.timeframe.upper() == "1D" else FOUR_HOURS_NS
    eval_start_ns = int(dt.datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1e9)
    eval_end_excl_ns = int(
        (dt.datetime(end_date.year, end_date.month, end_date.day, 0, 0, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1e9
    )

    symbols = sorted(candles_by_symbol.keys())
    ind_map: Dict[str, Dict[str, np.ndarray]] = {}
    ts_to_idx: Dict[str, Dict[int, int]] = {}
    funding_map: Dict[str, Dict[int, float]] = {}
    all_ts_set = set()

    for sym in symbols:
        cdf = candles_by_symbol[sym].filter(pl.col("ts_open_ns") < eval_end_excl_ns).sort("ts_open_ns")
        if cdf.height == 0:
            continue
        ind = compute_indicators_for_asset(cdf, cfg)
        ind_map[sym] = ind
        idx_lookup: Dict[int, int] = {}
        for idx, ts in enumerate(ind["ts_open"]):
            t_int = int(ts)
            idx_lookup[t_int] = idx
            if t_int >= eval_start_ns:
                all_ts_set.add(t_int)
        ts_to_idx[sym] = idx_lookup

        fmap: Dict[int, float] = {}
        if cfg.enable_funding:
            fdf = funding_by_symbol.get(sym)
            if fdf is not None and fdf.height > 0:
                fdf_filt = fdf.filter(pl.col("ts_funding_ns") <= eval_end_excl_ns)
                if cfg.timeframe.upper() == "1D":
                    # Aggregate all 3 UTC 8H settlements (00:00, 08:00, 16:00 UTC) into that UTC day's close
                    for t_f, rate in zip(fdf_filt["ts_funding_ns"].to_list(), fdf_filt["funding_rate"].to_list()):
                        day_close_ns = ((int(t_f) // DAY_NS) + 1) * DAY_NS
                        fmap[day_close_ns] = fmap.get(day_close_ns, 0.0) + float(rate)
                else:
                    for t_f, rate in zip(fdf_filt["ts_funding_ns"].to_list(), fdf_filt["funding_rate"].to_list()):
                        fmap[int(t_f)] = float(rate)
        funding_map[sym] = fmap

    timeline = sorted(all_ts_set)
    realized_equity = cfg.initial_equity
    peak_equity = cfg.initial_equity
    open_positions: Dict[str, OpenPosition] = {}
    pending_signals: List[PendingSignal] = []
    last_known_price: Dict[str, float] = {}

    fills_rows: List[Tuple] = []
    eq_rows: List[Tuple] = []

    # Seed pending_signals from the bar strictly before eval_start_ns if available
    for sym in symbols:
        if sym not in ind_map:
            continue
        ind = ind_map[sym]
        # Find last bar strictly before eval_start_ns
        prev_idx = int(np.searchsorted(ind["ts_open"], eval_start_ns, side="left")) - 1
        if prev_idx >= 0:
            last_known_price[sym] = float(ind["close"][prev_idx])
            if int(ind["ts_close"][prev_idx]) == eval_start_ns:
                sig = _evaluate_signal_at_bar(sym, ind, prev_idx, cfg)
                if sig is not None:
                    pending_signals.append(sig)

    for ts_open in timeline:
        ts_close = ts_open + bar_duration_ns

        # Update open-of-bar reference prices for MTM equity at bar open
        open_prices: Dict[str, float] = {}
        for sym, pos in open_positions.items():
            idx = ts_to_idx[sym].get(ts_open)
            open_prices[sym] = float(ind_map[sym]["open"][idx]) if idx is not None else last_known_price.get(sym, pos.entry_exec_price)

        # ------------------------------------------------------------------
        # Step A: Execute pending entries scheduled for open[T]
        # ------------------------------------------------------------------
        if pending_signals:
            # Deterministic ordering: largest breakout distance % first, tie-break alphabetical
            pending_signals.sort(key=lambda s: (-s.breakout_dist_pct, s.symbol))
            for sig in pending_signals:
                if sig.symbol in open_positions:
                    continue
                idx = ts_to_idx[sig.symbol].get(ts_open)
                if idx is None:
                    continue

                ind = ind_map[sig.symbol]
                entry_ref = float(ind["open"][idx])
                if entry_ref <= 0.0 or sig.atr_signal <= 0.0:
                    continue

                # Compute current MTM equity at bar open
                unreal_open = sum(
                    p.side * (open_prices[s] - p.entry_exec_price) * p.qty
                    for s, p in open_positions.items()
                )
                current_equity = realized_equity + unreal_open
                if current_equity <= 0.0:
                    continue

                exec_price = (
                    entry_ref * (1.0 + cfg.entry_slippage_rate)
                    if sig.side == 1
                    else entry_ref * (1.0 - cfg.entry_slippage_rate)
                )

                stop_dist_pct = (cfg.init_stop_atr * sig.atr_signal) / entry_ref
                if stop_dist_pct <= 0.0:
                    continue

                target_notional = (current_equity * cfg.risk_per_trade_pct) / stop_dist_pct
                # Cap 1: max 35% of current_equity per asset
                notional = min(target_notional, cfg.max_asset_weight * current_equity)

                # Cap 2: max gross leverage across portfolio (2.0x Perp, 1.0x Spot)
                current_gross = sum(p.qty * open_prices[s] for s, p in open_positions.items())
                avail_gross = max(0.0, cfg.max_gross_leverage * current_equity - current_gross)
                notional = min(notional, avail_gross)
                if notional <= 0.0:
                    continue

                qty = notional / exec_price
                init_stop = (
                    exec_price - cfg.init_stop_atr * sig.atr_signal
                    if sig.side == 1
                    else exec_price + cfg.init_stop_atr * sig.atr_signal
                )

                # Cap 3: max 4.0% portfolio heat (open risk)
                current_heat = sum(
                    max(0.0, p.side * (p.entry_exec_price - p.stop_price) * p.qty)
                    for p in open_positions.values()
                )
                new_risk = max(0.0, sig.side * (exec_price - init_stop) * qty)
                if current_heat + new_risk > cfg.max_portfolio_heat_pct * current_equity + 1e-9:
                    continue

                entry_fee = notional * cfg.taker_fee_rate
                entry_slippage = abs(exec_price - entry_ref) * qty
                realized_equity -= entry_fee

                pos = OpenPosition(
                    symbol=sig.symbol,
                    side=sig.side,
                    qty=qty,
                    entry_ref_price=entry_ref,
                    entry_exec_price=exec_price,
                    stop_price=init_stop,
                    highest_high=exec_price,
                    lowest_low=exec_price,
                    entry_fee_usd=entry_fee,
                    entry_slippage_usd=entry_slippage,
                    funding_accrued_usd=0.0,
                    entry_ts_ns=ts_open,
                )
                open_positions[sig.symbol] = pos
                open_prices[sig.symbol] = entry_ref

                fills_rows.append(
                    (
                        run_id,
                        sig.symbol,
                        sig.side,
                        "ENTRY",
                        ts_open,
                        exec_price,
                        qty,
                        notional,
                        entry_fee,
                        entry_slippage,
                        0.0,
                        0.0,
                        -entry_fee,
                    )
                )
            pending_signals.clear()

        # ------------------------------------------------------------------
        # Step B: Worst-case intrabar Stop/Trailing check + 8H/Daily Funding
        # ------------------------------------------------------------------
        closed_symbols: List[str] = []
        for sym, pos in open_positions.items():
            idx = ts_to_idx[sym].get(ts_open)
            if idx is None:
                continue

            ind = ind_map[sym]
            bar_o = float(ind["open"][idx])
            bar_h = float(ind["high"][idx])
            bar_l = float(ind["low"][idx])
            bar_c = float(ind["close"][idx])
            bar_atr = float(ind["atr"][idx])
            last_known_price[sym] = bar_c

            # 1. Check stop_prev FIRST (worst-case intrabar, handles gap-through)
            stopped = False
            raw_exit = 0.0
            if pos.side == 1 and bar_l <= pos.stop_price:
                stopped = True
                raw_exit = min(bar_o, pos.stop_price)
            elif pos.side == -1 and bar_h >= pos.stop_price:
                stopped = True
                raw_exit = max(bar_o, pos.stop_price)

            if stopped:
                exit_exec = (
                    raw_exit * (1.0 - cfg.exit_slippage_rate)
                    if pos.side == 1
                    else raw_exit * (1.0 + cfg.exit_slippage_rate)
                )
                exit_notional = pos.qty * exit_exec
                exit_fee = exit_notional * cfg.taker_fee_rate
                exit_slippage = abs(exit_exec - raw_exit) * pos.qty

                # Price-only gross PnL before slippage & fees; net PnL includes all costs + accrued funding
                gross_pnl = pos.side * (raw_exit - pos.entry_ref_price) * pos.qty
                exec_pnl = pos.side * (exit_exec - pos.entry_exec_price) * pos.qty
                realized_equity += exec_pnl - exit_fee

                net_trade_pnl = (
                    gross_pnl
                    - (pos.entry_fee_usd + exit_fee)
                    - (pos.entry_slippage_usd + exit_slippage)
                    + pos.funding_accrued_usd
                )

                fills_rows.append(
                    (
                        run_id,
                        sym,
                        -pos.side,
                        "STOP_EXIT",
                        ts_close,
                        exit_exec,
                        pos.qty,
                        exit_notional,
                        exit_fee,
                        exit_slippage,
                        pos.funding_accrued_usd,
                        gross_pnl,
                        net_trade_pnl,
                    )
                )
                closed_symbols.append(sym)
                continue

            # 2. Position survived bar T: apply funding settlement at ts_close if enabled
            if cfg.enable_funding:
                f_rate = funding_map[sym].get(ts_close)
                if f_rate is not None and f_rate != 0.0:
                    mark_notional = pos.qty * bar_c
                    # funding_rate > 0 => Long pays (-), Short receives (+)
                    cashflow = -pos.side * mark_notional * f_rate
                    realized_equity += cashflow
                    pos.funding_accrued_usd += cashflow

            # 3. Update highest_high / lowest_low and move Chandelier trailing stop strictly in favor
            if pos.side == 1:
                if bar_h > pos.highest_high:
                    pos.highest_high = bar_h
                if not math.isnan(bar_atr) and bar_atr > 0.0:
                    pos.stop_price = max(pos.stop_price, pos.highest_high - cfg.trail_atr * bar_atr)
            else:
                if bar_l < pos.lowest_low:
                    pos.lowest_low = bar_l
                if not math.isnan(bar_atr) and bar_atr > 0.0:
                    pos.stop_price = min(pos.stop_price, pos.lowest_low + cfg.trail_atr * bar_atr)

        for sym in closed_symbols:
            del open_positions[sym]

        # Update last_known_price for all symbols with a candle at ts_open
        for sym in symbols:
            if sym not in ind_map:
                continue
            idx = ts_to_idx[sym].get(ts_open)
            if idx is not None:
                last_known_price[sym] = float(ind_map[sym]["close"][idx])

        # ------------------------------------------------------------------
        # Step C: Record Mark-to-Market equity_curve snapshot at ts_close
        # ------------------------------------------------------------------
        unrealized_pnl = 0.0
        gross_notional_close = 0.0
        portfolio_heat = 0.0
        for sym, pos in open_positions.items():
            mark = last_known_price.get(sym, pos.entry_exec_price)
            unrealized_pnl += pos.side * (mark - pos.entry_exec_price) * pos.qty
            gross_notional_close += pos.qty * mark
            portfolio_heat += max(0.0, pos.side * (pos.entry_exec_price - pos.stop_price) * pos.qty)

        total_equity = realized_equity + unrealized_pnl
        if total_equity > peak_equity:
            peak_equity = total_equity
        dd_pct = 100.0 * max(0.0, peak_equity - total_equity) / peak_equity if peak_equity > 0.0 else 0.0
        gross_lev = gross_notional_close / total_equity if total_equity > 0.0 else 0.0
        heat_pct = 100.0 * portfolio_heat / total_equity if total_equity > 0.0 else 0.0

        eq_rows.append(
            (
                run_id,
                ts_close,
                realized_equity,
                unrealized_pnl,
                total_equity,
                gross_lev,
                heat_pct,
                len(open_positions),
                dd_pct,
            )
        )

        # ------------------------------------------------------------------
        # Step D: Evaluate new signals at close of bar T for open of bar T+1
        # ------------------------------------------------------------------
        for sym in symbols:
            if sym in open_positions or sym not in ind_map:
                continue
            idx = ts_to_idx[sym].get(ts_open)
            if idx is None:
                continue
            sig = _evaluate_signal_at_bar(sym, ind_map[sym], idx, cfg)
            if sig is not None:
                pending_signals.append(sig)

    fills_schema = {
        "run_id": pl.Utf8,
        "symbol": pl.Utf8,
        "side": pl.Int8,
        "event": pl.Utf8,
        "ts_ns": pl.Int64,
        "price": pl.Float64,
        "qty": pl.Float64,
        "notional": pl.Float64,
        "fee_usd": pl.Float64,
        "slippage_usd": pl.Float64,
        "funding_accrued_usd": pl.Float64,
        "gross_pnl_usd": pl.Float64,
        "net_pnl_usd": pl.Float64,
    }
    eq_schema = {
        "run_id": pl.Utf8,
        "ts_ns": pl.Int64,
        "realized_equity": pl.Float64,
        "unrealized_pnl": pl.Float64,
        "total_equity": pl.Float64,
        "gross_leverage": pl.Float64,
        "portfolio_heat_pct": pl.Float64,
        "open_positions": pl.Int32,
        "drawdown_pct": pl.Float64,
    }

    fills_df = pl.DataFrame(fills_rows, schema=fills_schema, orient="row") if fills_rows else pl.DataFrame(schema=fills_schema)
    eq_df = pl.DataFrame(eq_rows, schema=eq_schema, orient="row") if eq_rows else pl.DataFrame(schema=eq_schema)
    return fills_df, eq_df


def _evaluate_signal_at_bar(sym: str, ind: Dict[str, np.ndarray], idx: int, cfg: BacktestConfig) -> Optional[PendingSignal]:
    liq = ind["liq_30d"][idx]
    dn_h = ind["dn_high"][idx]
    dn_l = ind["dn_low"][idx]
    ema_v = ind["ema"][idx]
    atr_v = ind["atr"][idx]
    c_v = ind["close"][idx]

    if (
        math.isnan(liq)
        or math.isnan(dn_h)
        or math.isnan(dn_l)
        or math.isnan(ema_v)
        or math.isnan(atr_v)
        or atr_v <= 0.0
        or c_v <= 0.0
    ):
        return None

    if liq < cfg.min_daily_vol_usd:
        return None

    if c_v > dn_h and c_v > ema_v:
        dist = (c_v - dn_h) / dn_h if dn_h > 0.0 else 0.0
        return PendingSignal(symbol=sym, side=1, atr_signal=float(atr_v), breakout_dist_pct=float(dist))

    if cfg.allow_short and c_v < dn_l and c_v < ema_v:
        dist = (dn_l - c_v) / dn_l if dn_l > 0.0 else 0.0
        return PendingSignal(symbol=sym, side=-1, atr_signal=float(atr_v), breakout_dist_pct=float(dist))

    return None


def load_basket_data(
    symbols: List[str],
    data_dir: Path,
    timeframe: str = "4H",
) -> Tuple[Dict[str, pl.DataFrame], Dict[str, pl.DataFrame]]:
    candles: Dict[str, pl.DataFrame] = {}
    funding: Dict[str, pl.DataFrame] = {}
    for sym in symbols:
        c_path = data_dir / "raw" / "candles_4h" / f"symbol={sym}" / "candles_4h.parquet"
        f_path = data_dir / "raw" / "funding_8h" / f"symbol={sym}" / "funding_8h.parquet"
        if c_path.exists():
            df_c = pl.read_parquet(c_path)
            candles[sym] = resample_4h_to_1d(df_c) if timeframe.upper() == "1D" else df_c
        if f_path.exists():
            funding[sym] = pl.read_parquet(f_path)
    return candles, funding


def save_backtest_results(run_id: str, data_dir: Path, fills_df: pl.DataFrame, eq_df: pl.DataFrame) -> Path:
    out_dir = data_dir / "results" / f"run_id={run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    f_tmp = out_dir / "fills.parquet.tmp"
    e_tmp = out_dir / "equity_curve.parquet.tmp"
    fills_df.write_parquet(f_tmp, compression="zstd")
    eq_df.write_parquet(e_tmp, compression="zstd")
    os.replace(f_tmp, out_dir / "fills.parquet")
    os.replace(e_tmp, out_dir / "equity_curve.parquet")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-Asset 4H Trend Following Portfolio Backtester")
    parser.add_argument("--symbols", default=",".join(DEFAULT_BASKET))
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2025-06-30")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run-id", default="dev_trend4h_n60_t35")
    parser.add_argument("--donchian-n", type=int, default=60)
    parser.add_argument("--trail-atr", type=float, default=3.5)
    parser.add_argument("--unlock-oos", action="store_true")
    args = parser.parse_args()

    d0 = dt.date.fromisoformat(args.start_date)
    d1 = dt.date.fromisoformat(args.end_date)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    data_dir = Path(args.data_dir)

    cfg = BacktestConfig(donchian_n=args.donchian_n, trail_atr=args.trail_atr)
    candles, funding = load_basket_data(symbols, data_dir)
    fills_df, eq_df = run_portfolio_backtest(
        candles, funding, d0, d1, cfg, run_id=args.run_id, unlock_oos=args.unlock_oos
    )
    save_backtest_results(args.run_id, data_dir, fills_df, eq_df)

    n_exits = fills_df.filter(pl.col("event") == "STOP_EXIT").height
    final_eq = float(eq_df["total_equity"][-1]) if eq_df.height > 0 else cfg.initial_equity
    max_dd = float(eq_df["drawdown_pct"].max()) if eq_df.height > 0 else 0.0
    print(
        f"[trend_4h] run_id={args.run_id} (N={cfg.donchian_n}, trail={cfg.trail_atr}): "
        f"ClosedTrades={n_exits}, FinalEquity=${final_eq:,.2f} ({(final_eq/cfg.initial_equity - 1)*100:+.2f}%), "
        f"MaxDD={max_dd:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
