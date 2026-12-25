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
    DAY_NS,
    FOUR_HOURS_NS,
    BacktestConfig,
    resample_4h_to_1d,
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


def _make_daily_candles(
    start_dt: dt.datetime,
    bars: list[tuple[float, float, float, float, float]],
) -> pl.DataFrame:
    t0 = int(start_dt.timestamp() * 1e9)
    rows = []
    for i, (o, h, l, c, vq) in enumerate(bars):
        ts_o = t0 + i * DAY_NS
        rows.append((ts_o, ts_o + DAY_NS, float(o), float(h), float(l), float(c), 1.0, float(vq)))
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


def test_resample_4h_to_1d_causal_and_complete():
    """
    Validates exact OHLCV aggregation from 4H to 1D and strict discarding of incomplete days (< 6 bars).
    """
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    # Day 1: 6 complete 4H bars; Day 2: only 4 4H bars (incomplete -> must be discarded)
    bars_4h = [
        (100, 105, 98, 102, 10_000_000.0),
        (102, 110, 101, 108, 12_000_000.0),
        (108, 109, 95, 97, 8_000_000.0),
        (97, 103, 96, 101, 9_000_000.0),
        (101, 106, 100, 104, 11_000_000.0),
        (104, 107, 103, 106, 15_000_000.0),
        # Day 2 (only 4 bars -> incomplete)
        (106, 120, 105, 115, 10_000_000.0),
        (115, 118, 110, 112, 10_000_000.0),
        (112, 114, 111, 113, 10_000_000.0),
        (113, 116, 112, 115, 10_000_000.0),
    ]
    df_4h = _make_candles(start_dt, bars_4h)
    df_1d = resample_4h_to_1d(df_4h)

    assert df_1d.height == 1
    assert df_1d["open"][0] == pytest.approx(100.0)
    assert df_1d["high"][0] == pytest.approx(110.0)
    assert df_1d["low"][0] == pytest.approx(95.0)
    assert df_1d["close"][0] == pytest.approx(106.0)
    assert df_1d["vol_quote"][0] == pytest.approx(65_000_000.0)
    assert df_1d["ts_close_ns"][0] - df_1d["ts_open_ns"][0] == DAY_NS


def test_spot_long_only_constraints():
    """
    Validates spot_1d_long_only constraints:
      - Zero Short entries even on strong breakdown
      - Funding = $0.00 even if funding dataframe has large rates
      - Spot Taker fee = 10 bps per side (0.0010)
      - Gross leverage <= 1.0x across all bars even with 5 simultaneous Long signals
    """
    cfg = BacktestConfig(
        timeframe="1D",
        donchian_n=5,
        ema_len=5,
        atr_len=3,
        init_stop_atr=2.0,
        trail_atr=3.0,
        liquidity_lookback_bars=5,
        min_daily_vol_usd=50_000_000.0,
        max_asset_weight=0.35,
        max_gross_leverage=1.0,
        taker_fee_rate=0.0010,
        entry_slippage_rate=0.0,
        exit_slippage_rate=0.0,
        allow_short=False,
        enable_funding=False,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    t0 = int(start_dt.timestamp() * 1e9)

    # Strong breakdown on SHORT_COIN -> must produce ZERO entries
    short_bars = [
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 100, 80, 82, 60_000_000.0),
        (81, 82, 79, 80, 60_000_000.0),
    ]
    # Strong breakout on 5 LONG coins simultaneously (each wants 35% -> 5*35% = 175%, must be capped at <= 1.0x!)
    long_bars = [
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 110, 100, 109, 60_000_000.0),
        (110, 110, 110, 110, 60_000_000.0),
    ]
    # Huge funding rate on day 6 -> must be ignored because enable_funding=False
    huge_funding = pl.DataFrame(
        {"ts_funding_ns": [t0 + 6 * DAY_NS + 8 * 3600 * 1_000_000_000], "funding_rate": [0.10]},
        schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64},
    )

    candles = {"SHORT-USDT-SWAP": _make_daily_candles(start_dt, short_bars)}
    funding = {"SHORT-USDT-SWAP": huge_funding}
    for i in range(5):
        s = f"LONG{i}-USDT-SWAP"
        candles[s] = _make_daily_candles(start_dt, long_bars)
        funding[s] = huge_funding

    fills, eq = run_portfolio_backtest(
        candles, funding, dt.date(2023, 1, 1), dt.date(2023, 1, 10), cfg, run_id="t6_spot"
    )
    entries = fills.filter(pl.col("event") == "ENTRY")
    assert entries.height > 0
    # Zero Short entries
    assert entries.filter(pl.col("side") == -1).height == 0
    assert entries.filter(pl.col("symbol") == "SHORT-USDT-SWAP").height == 0
    # Exact 10 bps fee per side
    for notional, fee in zip(entries["notional"].to_list(), entries["fee_usd"].to_list()):
        assert fee == pytest.approx(notional * 0.0010)
    # Gross leverage strictly <= 1.0x (allowing tiny floating/fee equity shift)
    assert float(eq["gross_leverage"].max()) <= 1.002
    # Zero funding deducted: final equity == initial_equity - total entry fees (since day 6 stayed flat at 110)
    total_fees = float(entries["fee_usd"].sum())
    assert float(eq["total_equity"][-1]) == pytest.approx(cfg.initial_equity - total_fees, abs=1e-4)


def test_daily_funding_aggregation_perp():
    """
    Validates that in perp_1d mode, all 3 UTC 8H funding settlements (00:00, 08:00, 16:00 UTC)
    within the day are summed and applied with the correct sign (-side * notional * sum_rates).
    """
    cfg = BacktestConfig(
        timeframe="1D",
        donchian_n=5,
        ema_len=5,
        atr_len=3,
        init_stop_atr=2.0,
        trail_atr=3.0,
        liquidity_lookback_bars=5,
        min_daily_vol_usd=50_000_000.0,
        taker_fee_rate=0.0,
        entry_slippage_rate=0.0,
        exit_slippage_rate=0.0,
        allow_short=True,
        enable_funding=True,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    t0 = int(start_dt.timestamp() * 1e9)
    day6_start = t0 + 6 * DAY_NS
    # 3 funding settlements on Day 6: 00:00 (+0.001), 08:00 (+0.002), 16:00 (+0.003) => sum = +0.006
    f_df = pl.DataFrame(
        {
            "ts_funding_ns": [
                day6_start,
                day6_start + 8 * 3600 * 1_000_000_000,
                day6_start + 16 * 3600 * 1_000_000_000,
            ],
            "funding_rate": [0.001, 0.002, 0.003],
        },
        schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64},
    )

    long_bars = [
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 110, 100, 109, 60_000_000.0),
        (110, 110, 110, 110, 60_000_000.0),  # Day 6 flat @ 110
    ]
    fills_l, eq_l = run_portfolio_backtest(
        {"BTC-USDT-SWAP": _make_daily_candles(start_dt, long_bars)},
        {"BTC-USDT-SWAP": f_df},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 10),
        cfg,
        run_id="t7_daily_fund_long",
    )
    notional_l = float(fills_l["notional"][0])
    expected_eq_l = cfg.initial_equity - notional_l * 0.006
    assert float(eq_l["total_equity"][-1]) == pytest.approx(expected_eq_l, abs=1e-4)

    short_bars = [
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 101, 99, 100, 60_000_000.0),
        (100, 100, 90, 91, 60_000_000.0),
        (90, 90, 90, 90, 60_000_000.0),  # Day 6 flat @ 90
    ]
    fills_s, eq_s = run_portfolio_backtest(
        {"BTC-USDT-SWAP": _make_daily_candles(start_dt, short_bars)},
        {"BTC-USDT-SWAP": f_df},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 10),
        cfg,
        run_id="t7_daily_fund_short",
    )
    notional_s = float(fills_s["notional"][0])
    expected_eq_s = cfg.initial_equity + notional_s * 0.006
    assert float(eq_s["total_equity"][-1]) == pytest.approx(expected_eq_s, abs=1e-4)


def test_plateau_center_rule_and_buy_and_hold_benchmarks():
    """
    Validates:
      1. Deterministic plateau center selection rule (select_plateau_center)
      2. Buy & Hold BTC and Equal-Weight basket benchmarks with 10 bps Spot entry fee
    """
    from trend_report import compute_buy_and_hold_benchmarks, select_plateau_center

    # Plateau center deterministic rules
    assert select_plateau_center([3.5, 4.0]) is None            # < 3 approved -> REJECTED
    assert select_plateau_center([3.5, 4.0, 4.5, 5.0]) == 4.0   # 4/4 -> conservative interior 4.0
    assert select_plateau_center([3.5, 4.0, 4.5]) == 4.0        # {3.5, 4.0, 4.5} -> 4.0
    assert select_plateau_center([4.0, 4.5, 5.0]) == 4.5        # {4.0, 4.5, 5.0} -> 4.5
    assert select_plateau_center([3.5, 4.5, 5.0]) == 4.5        # other 3 -> median (4.5)
    assert select_plateau_center([3.5, 4.0, 5.0]) == 4.0        # other 3 -> median (4.0)

    # Buy & Hold benchmarks: 2 assets (BTC doubles 100 -> 200; ETH drops 100 -> 50)
    # Initial $10,000 minus 10 bps entry fee = $9,990 invested:
    #   BTC B&H: $9,990 * (200/100) = $19,980.00 (+99.80%)
    #   Equal-weight 2-coin basket: $4,995 * 2 + $4,995 * 0.5 = $9,990 + $2,497.50 = $12,487.50 (+24.875%)
    start_dt = dt.datetime(2025, 7, 1, 0, 0, tzinfo=dt.timezone.utc)
    btc_bars = [
        (100, 120, 95, 110, 100_000_000.0),
        (110, 150, 105, 150, 100_000_000.0),
        (150, 210, 140, 200, 100_000_000.0),
    ]
    eth_bars = [
        (100, 105, 85, 90, 100_000_000.0),
        (90, 95, 65, 70, 100_000_000.0),
        (70, 75, 45, 50, 100_000_000.0),
    ]
    candles_1d = {
        "BTC-USDT-SWAP": _make_daily_candles(start_dt, btc_bars),
        "ETH-USDT-SWAP": _make_daily_candles(start_dt, eth_bars),
    }
    bm = compute_buy_and_hold_benchmarks(
        candles_1d, dt.date(2025, 7, 1), dt.date(2025, 7, 3), initial_equity=10_000.0, spot_fee_rate=0.0010
    )
    assert bm["buy_and_hold_btc"]["final_equity_usd"] == pytest.approx(19_980.0, abs=1e-2)
    assert bm["buy_and_hold_btc"]["total_return_pct"] == pytest.approx(99.80, abs=1e-2)
    assert bm["buy_and_hold_btc"]["avg_exposure_pct"] == 100.0
    assert bm["buy_and_hold_equal_weight_8"]["final_equity_usd"] == pytest.approx(12_487.50, abs=1e-2)
    assert bm["buy_and_hold_equal_weight_8"]["total_return_pct"] == pytest.approx(24.88, abs=1e-2)
    assert bm["buy_and_hold_equal_weight_8"]["avg_exposure_pct"] == 100.0


