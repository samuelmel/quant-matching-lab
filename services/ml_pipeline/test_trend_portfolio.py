#!/usr/bin/env python3
"""
Unit Tests for Multi-Asset 4H Trend Following Portfolio Backtester:
  1. test_no_lookahead_signal_and_liquidity
  2. test_worst_case_intrabar_stop_and_gap
  3. test_funding_rate_sign_convention
  4. test_portfolio_heat_and_leverage_caps
  5. test_oos_vault_guard
"""
from __future__ import annotations

import datetime as dt
import math
import pytest
import polars as pl

from trend_portfolio_backtester import (
    FOUR_HOURS_NS,
    BacktestConfig,
    run_portfolio_backtest,
)


def _make_candles(
    start_dt: dt.datetime,
    bars: list[tuple[float, float, float, float, float]],
) -> pl.DataFrame:
    """bars: list of (open, high, low, close, vol_quote)"""
    t0 = int(start_dt.timestamp() * 1e9)
    rows = []
    for i, (o, h, l, c, vq) in enumerate(bars):
        ts_o = t0 + i * FOUR_HOURS_NS
        rows.append((ts_o, ts_o + FOUR_HOURS_NS, float(o), float(h), float(l), float(c), 1.0, float(vq)))
    return pl.DataFrame(
        rows,
        schema={
            "ts_open_ns": pl.Int64,
            "ts_close_ns": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "vol_base": pl.Float64,
            "vol_quote": pl.Float64,
        },
        orient="row",
    )


def _empty_funding() -> pl.DataFrame:
    return pl.DataFrame(schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64})


def test_no_lookahead_signal_and_liquidity():
    """
    Verifies:
      - Entry occurs strictly at open[t+1] after signal bar t closes (never at close[t]).
      - Liquidity filter uses ONLY strictly past bars (< t): a huge volume spike on bar t itself
        must NOT qualify bar t for entry on t+1.
    """
    cfg = BacktestConfig(
        donchian_n=5,
        ema_len=5,
        atr_len=3,
        liquidity_lookback_bars=5,
        min_daily_vol_usd=50_000_000.0,
        taker_fee_rate=0.0,
        entry_slippage_rate=0.0,
        exit_slippage_rate=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)

    # Case A: Bars 0..4 have low volume (1M/bar -> 6M/day < 50M). Bar 5 has breakout AND huge volume (100M/bar),
    # but liq_30d[5] only looks at bars 0..4 -> MUST NOT enter on bar 6!
    bars_low_liq = [
        (100, 101, 99, 100, 1_000_000.0),
        (100, 101, 99, 100, 1_000_000.0),
        (100, 101, 99, 100, 1_000_000.0),
        (100, 101, 99, 100, 1_000_000.0),
        (100, 101, 99, 100, 1_000_000.0),
        (100, 110, 100, 109, 100_000_000.0),  # signal bar t=5, huge vol on t=5 itself
        (112, 113, 111, 112, 100_000_000.0),  # bar 6: should NOT have entered here
    ]
    fills_a, _ = run_portfolio_backtest(
        {"BTC-USDT-SWAP": _make_candles(start_dt, bars_low_liq)},
        {"BTC-USDT-SWAP": _empty_funding()},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t1_a",
    )
    assert fills_a.height == 0

    # Case B: Bars 0..4 have high volume (10M/bar -> 60M/day >= 50M). Bar 5 breaks out (close=109 > max_high=101).
    # Entry MUST occur at bar 6 open = 112.0 (never at bar 5 close = 109.0).
    bars_high_liq = [
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 110, 100, 109, 10_000_000.0),  # signal bar t=5
        (112, 113, 111, 112, 10_000_000.0),  # bar 6 open=112.0
    ]
    fills_b, _ = run_portfolio_backtest(
        {"BTC-USDT-SWAP": _make_candles(start_dt, bars_high_liq)},
        {"BTC-USDT-SWAP": _empty_funding()},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t1_b",
    )
    assert fills_b.height == 1
    assert fills_b["event"][0] == "ENTRY"
    assert fills_b["price"][0] == pytest.approx(112.0)
    expected_ts = int(start_dt.timestamp() * 1e9) + 6 * FOUR_HOURS_NS
    assert fills_b["ts_ns"][0] == expected_ts


def test_worst_case_intrabar_stop_and_gap():
    """
    Verifies worst-case intrabar rule:
      - If bar k breaches stop_prev AND makes a new high, it MUST exit at min(open[k], stop_prev)
        BEFORE moving the trailing stop.
      - Gap-down open below stop_prev fills at open[k] (not stop_prev).
    """
    cfg = BacktestConfig(
        donchian_n=5,
        ema_len=5,
        atr_len=3,
        init_stop_atr=2.5,
        trail_atr=3.5,
        liquidity_lookback_bars=5,
        min_daily_vol_usd=10_000_000.0,
        taker_fee_rate=0.0,
        entry_slippage_rate=0.0,
        exit_slippage_rate=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)

    # Flat bars 0..4 (range=2 -> ATR≈2.0), bar 5 breaks out (close=105), entry at bar 6 open=106.
    # Bar 7 gaps down to open=80.0 (below stop_prev ~ 98) AND spikes to high=150.0.
    # Must stop out at min(80.0, stop_prev) = 80.0!
    bars = [
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 106, 100, 105, 10_000_000.0),  # bar 5 signal
        (106, 108, 105, 107, 10_000_000.0),  # bar 6 entry @ 106
        (80, 150, 79, 145, 10_000_000.0),    # bar 7 gap down open=80 < stop_prev AND huge high=150
    ]
    fills, _ = run_portfolio_backtest(
        {"ETH-USDT-SWAP": _make_candles(start_dt, bars)},
        {"ETH-USDT-SWAP": _empty_funding()},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t2_gap",
    )
    assert fills.height == 2
    assert fills["event"][1] == "STOP_EXIT"
    assert fills["price"][1] == pytest.approx(80.0)


def test_funding_rate_sign_convention():
    """
    Verifies: positive funding_rate (> 0) debits Long (-) and credits Short (+) in equity_curve.
    """
    cfg = BacktestConfig(
        donchian_n=5,
        ema_len=5,
        atr_len=3,
        liquidity_lookback_bars=5,
        min_daily_vol_usd=10_000_000.0,
        taker_fee_rate=0.0,
        entry_slippage_rate=0.0,
        exit_slippage_rate=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    t0 = int(start_dt.timestamp() * 1e9)
    # Bar 6 closes at t0 + 7*4H; attach a +1% (0.01) funding rate at bar 6 close
    funding_ts = t0 + 7 * FOUR_HOURS_NS
    funding_df = pl.DataFrame(
        {"ts_funding_ns": [funding_ts], "funding_rate": [0.01]},
        schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64},
    )

    # Long setup: enters at bar 6 open=110, bar 6 stays flat at close=110
    long_bars = [
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 110, 100, 109, 10_000_000.0),
        (110, 110, 110, 110, 10_000_000.0),
    ]
    _, eq_long = run_portfolio_backtest(
        {"BTC-USDT-SWAP": _make_candles(start_dt, long_bars)},
        {"BTC-USDT-SWAP": funding_df},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t3_long",
    )
    assert float(eq_long["total_equity"][-1]) < cfg.initial_equity  # Long PAID positive funding

    # Short setup: enters at bar 6 open=90, bar 6 stays flat at close=90
    short_bars = [
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 101, 99, 100, 10_000_000.0),
        (100, 100, 90, 91, 10_000_000.0),
        (90, 90, 90, 90, 10_000_000.0),
    ]
    _, eq_short = run_portfolio_backtest(
        {"BTC-USDT-SWAP": _make_candles(start_dt, short_bars)},
        {"BTC-USDT-SWAP": funding_df},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t3_short",
    )
    assert float(eq_short["total_equity"][-1]) > cfg.initial_equity  # Short RECEIVED positive funding


def test_portfolio_heat_and_leverage_caps():
    """
    Verifies:
      - Per-asset 35% cap on notional
      - Gross leverage <= 2.0x
      - Portfolio heat <= 4.0% (blocks 6th simultaneous 0.75% risk trade since 6*0.75% = 4.5% > 4.0%)
      - Heat drops to 0% once trailing stop moves above breakeven.
    """
    cfg = BacktestConfig(
        donchian_n=5,
        ema_len=5,
        atr_len=3,
        init_stop_atr=2.5,
        trail_atr=2.0,
        liquidity_lookback_bars=5,
        min_daily_vol_usd=10_000_000.0,
        taker_fee_rate=0.0,
        entry_slippage_rate=0.0,
        exit_slippage_rate=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)

    # 7 identical assets all triggering Long simultaneously on bar 5 (each wants 0.75% risk -> max 5 fit under 4.0% heat!)
    # Bars 0..4 have range=10 (ATR=10 -> stop_dist=25 -> 25% -> target_notional = 75/0.25 = $300 < 35% cap)
    base_bars = [
        (100, 105, 95, 100, 10_000_000.0),
        (100, 105, 95, 100, 10_000_000.0),
        (100, 105, 95, 100, 10_000_000.0),
        (100, 105, 95, 100, 10_000_000.0),
        (100, 105, 95, 100, 10_000_000.0),
        (100, 110, 100, 109, 10_000_000.0),  # signal bar 5
        (110, 111, 109, 110, 10_000_000.0),  # bar 6: entries open (5 of 7 accepted -> heat = 3.75% <= 4.0%)
        (110, 200, 110, 195, 10_000_000.0),  # bar 7: huge rally moves trailing stop above entry -> heat drops to 0%
    ]
    syms = [f"ASSET{i}-USDT-SWAP" for i in range(7)]
    candles = {s: _make_candles(start_dt, base_bars) for s in syms}
    funding = {s: _empty_funding() for s in syms}

    fills, eq = run_portfolio_backtest(
        candles, funding, dt.date(2023, 1, 1), dt.date(2023, 1, 3), cfg, run_id="t4_heat"
    )
    entries_bar6 = fills.filter(pl.col("event") == "ENTRY")
    # At bar 6, at most 5 positions can open under 4.0% heat (5 * 0.75% = 3.75%, 6th would be 4.5% > 4.0%)
    bar6_ts = int(start_dt.timestamp() * 1e9) + 6 * FOUR_HOURS_NS
    assert entries_bar6.filter(pl.col("ts_ns") == bar6_ts).height == 5
    # Per-asset cap & leverage cap never violated
    assert float(entries_bar6["notional"].max()) <= cfg.max_asset_weight * cfg.initial_equity + 1e-6
    assert float(eq["gross_leverage"].max()) <= cfg.max_gross_leverage + 1e-6
    assert float(eq["portfolio_heat_pct"].max()) <= 4.0 + 1e-6
    # After bar 7 rally, trailing stop moves above breakeven -> heat drops to 0.0%
    assert float(eq["portfolio_heat_pct"][-1]) == pytest.approx(0.0)


def test_oos_vault_guard():
    """
    Verifies that attempting to run with end_date >= 2025-07-01 without unlock_oos=True raises ValueError.
    """
    cfg = BacktestConfig()
    with pytest.raises(ValueError, match="OOS VAULT GUARD"):
        run_portfolio_backtest(
            {},
            {},
            dt.date(2022, 1, 1),
            dt.date(2025, 7, 1),
            cfg,
            run_id="t5_oos_guard",
            unlock_oos=False,
        )
