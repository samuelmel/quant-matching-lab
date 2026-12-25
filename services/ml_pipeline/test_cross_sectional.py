#!/usr/bin/env python3
"""
Unit Tests for Cross-Sectional Market-Neutral L/S Matrix Backtester:
  1. test_dollar_neutral_matrix_and_funding_both_legs
  2. test_no_lookahead_ranking
  3. test_oos_vault_guard_cross_sectional
"""
from __future__ import annotations

import datetime as dt
import pytest
import polars as pl

from cross_sectional_backtest import (
    DAY_NS,
    CrossSectionalConfig,
    run_cross_sectional_backtest,
)


def _make_daily(start_dt: dt.datetime, closes: list[float], vol_q: float = 100_000_000.0) -> pl.DataFrame:
    t0 = int(start_dt.timestamp() * 1e9)
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c
        ts = t0 + i * DAY_NS
        rows.append((ts, ts + DAY_NS, float(o), max(o, c), min(o, c), float(c), 1.0, float(vol_q)))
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


def test_dollar_neutral_matrix_and_funding_both_legs():
    """
    Validates:
      - Strict dollar neutrality (net_leverage == 0.0, gross_leverage <= 2.0)
      - Funding on BOTH legs: Long pays positive funding, Short receives positive funding.
        If all Longs have funding=+0.01 and all Shorts have funding=-0.01, total funding is negative;
        if Longs have 0.0 and Shorts have +0.01, Short leg receives positive funding!
    """
    cfg = CrossSectionalConfig(
        factor="momentum_14d",
        top_n=2,
        buffer_n=3,
        top_liquid_k=10,
        min_history_days=16,
        vol_lookback=5,
        max_weight_per_asset=0.50,
        fee_rate_per_side=0.0,
        slip_rate_per_side=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    t0 = int(start_dt.timestamp() * 1e9)
    eval_dt = dt.date(2023, 1, 20)
    eval_ts = int(dt.datetime(2023, 1, 20, tzinfo=dt.timezone.utc).timestamp() * 1e9)

    # 4 assets: W1, W2 rally steadily (+2%/day); L1, L2 fall steadily (-2%/day); on eval day 20 all flat
    candles = {}
    funding = {}
    for name, drift in [("W1", 1.02), ("W2", 1.015), ("L1", 0.985), ("L2", 0.98)]:
        px = [100.0]
        for d in range(1, 22):
            # Keep slight noise so vol20 > 0; flat on eval day (idx 19 = Jan 20)
            if d == 19:
                px.append(px[-1])
            else:
                step = drift * (1.001 if d % 2 == 0 else 0.999)
                px.append(px[-1] * step)
        candles[name] = _make_daily(start_dt, px)
        # Positive funding ONLY on Short candidates L1, L2 on Jan 20 -> Short leg receives +1%!
        if name.startswith("L"):
            funding[name] = pl.DataFrame(
                {"ts_funding_ns": [eval_ts], "funding_rate": [0.01]},
                schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64},
            )
        else:
            funding[name] = _empty_funding()

    eq_df, meta = run_cross_sectional_backtest(candles, funding, eval_dt, eval_dt, cfg, run_id="t_cs_1")
    assert eq_df.height == 1
    assert float(eq_df["net_leverage"][0]) == pytest.approx(0.0, abs=1e-9)
    glev = float(eq_df["gross_leverage"][0])
    assert 1.9 <= glev <= 2.0 + 1e-9
    # Short leg has notional = $10,000 * (glev / 2), receives +1% funding
    expected_fund = 10_000.0 * (glev / 2.0) * 0.01
    assert float(eq_df["day_funding_pnl"][0]) == pytest.approx(expected_fund, abs=1e-3)
    assert meta["total_funding_pnl_usd"] == pytest.approx(expected_fund, abs=0.05)


def test_no_lookahead_ranking():
    """
    Validates that a massive price jump on day T itself does NOT alter the portfolio weights
    executed at open[T] (ranking uses strictly close[T-1]).
    """
    cfg = CrossSectionalConfig(
        factor="reversion_3d",
        top_n=2,
        buffer_n=2,
        top_liquid_k=10,
        min_history_days=10,
        vol_lookback=5,
        max_weight_per_asset=0.50,
        fee_rate_per_side=0.0,
        slip_rate_per_side=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    eval_dt = dt.date(2023, 1, 15)  # idx 14

    def _run_with_day14_shock(shock_a1: float):
        candles = {}
        funding = {}
        for name, base_drift in [("A1", 1.02), ("A2", 1.015), ("B1", 0.985), ("B2", 0.98)]:
            px = [100.0]
            for d in range(1, 16):
                if d == 14 and name == "A1":
                    px.append(px[-1] * shock_a1)
                else:
                    px.append(px[-1] * base_drift * (1.001 if d % 2 == 0 else 0.999))
            candles[name] = _make_daily(start_dt, px)
            funding[name] = _empty_funding()
        return run_cross_sectional_backtest(candles, funding, eval_dt, eval_dt, cfg, run_id="t_cs_nl")

    # Under reversion_3d, A1 was a recent winner (up to day 13) -> portfolio MUST Short A1 on day 14.
    # If A1 surges +50% on day 14, a causal Short loses money on day 14 (cannot peek at day 14 to go Long A1!).
    eq_up, _ = _run_with_day14_shock(1.50)
    eq_dn, _ = _run_with_day14_shock(0.50)
    assert float(eq_up["day_price_pnl"][0]) < 0.0
    assert float(eq_dn["day_price_pnl"][0]) > 0.0


def test_oos_vault_guard_cross_sectional():
    cfg = CrossSectionalConfig()
    with pytest.raises(ValueError, match="OOS VAULT GUARD"):
        run_cross_sectional_backtest(
            {},
            {},
            dt.date(2022, 1, 1),
            dt.date(2025, 7, 1),
            cfg,
            run_id="t_cs_oos",
            unlock_oos=False,
        )


def test_rebalance_cadence_and_1x_gross_cap():
    """Verifies gross_leverage=1.0x (0.5x Long / 0.5x Short) and zero turnover/cost on non-rebalance days."""
    cfg = CrossSectionalConfig(
        factor="momentum_14d",
        top_n=2,
        buffer_n=2,
        top_liquid_k=10,
        min_history_days=15,
        vol_lookback=5,
        gross_leverage=1.0,
        max_weight_per_asset=0.25,
        rebal_days=3,
        fee_rate_per_side=0.0005,
        slip_rate_per_side=0.0005,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    candles, funding = {}, {}
    for name, drift in [("A1", 1.012), ("A2", 1.008), ("B1", 0.992), ("B2", 0.988)]:
        px = [100.0]
        for d in range(1, 30):
            px.append(px[-1] * drift * (1.002 if d % 2 == 0 else 0.998))
        candles[name] = _make_daily(start_dt, px)
        funding[name] = _empty_funding()

    eq_df, _ = run_cross_sectional_backtest(
        candles, funding, dt.date(2023, 1, 21), dt.date(2023, 1, 27), cfg, run_id="t_cs_rb3"
    )
    assert eq_df.height == 7
    # Day 0 (step 0): rebalances to <= 1.0x gross
    assert float(eq_df["gross_leverage"][0]) <= 1.0001
    assert float(eq_df["day_turnover_frac"][0]) > 0.0
    # Days 1 & 2 (non-rebalance): strictly zero turnover and zero cost
    assert float(eq_df["day_turnover_frac"][1]) == pytest.approx(0.0, abs=1e-12)
    assert float(eq_df["day_cost_usd"][1]) == pytest.approx(0.0, abs=1e-12)
    assert float(eq_df["day_turnover_frac"][2]) == pytest.approx(0.0, abs=1e-12)
    assert float(eq_df["day_cost_usd"][2]) == pytest.approx(0.0, abs=1e-12)

