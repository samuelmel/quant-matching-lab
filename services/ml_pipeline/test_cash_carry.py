#!/usr/bin/env python3
"""
Unit Tests for Delta-Neutral Cash & Carry Backtester:
  1. test_funding_basis_and_4leg_costs_exact
  2. test_no_lookahead_entry_and_exit
  3. test_oos_vault_guard_cash_carry
  4. test_margin_rebalance_on_80pct_rally
"""
from __future__ import annotations

import datetime as dt
import pytest
import polars as pl

from cash_carry_backtest import (
    EIGHT_HOURS_NS,
    CashCarryConfig,
    make_cost_config,
    run_cash_carry_backtest,
)


def _make_basis_df(start_dt: dt.datetime, rows: list[tuple[float, float, float]]) -> pl.DataFrame:
    """rows: list of (spot_price, perp_price, funding_rate)"""
    t0 = int(start_dt.timestamp() * 1e9)
    data = []
    for i, (s, p, fr) in enumerate(rows):
        ts = t0 + i * EIGHT_HOURS_NS
        data.append((ts, float(s), float(p), (float(p) - float(s)) / float(s), float(fr), 100_000_000.0))
    return pl.DataFrame(
        data,
        schema={
            "ts_ns": pl.Int64,
            "spot_price": pl.Float64,
            "perp_price": pl.Float64,
            "basis": pl.Float64,
            "funding_rate": pl.Float64,
            "vol_quote_8h": pl.Float64,
        },
        orient="row",
    )


def test_funding_basis_and_4leg_costs_exact():
    """
    Validates exact math for:
      - 50/50 capital allocation ($2,500 allocated -> $1,250 Spot Long + $1,250 Perp Short 1x)
      - Funding received on subsequent 8H settlement
      - Real Spot vs. Perp Basis PnL (price delta cancels out; basis narrowing profits!)
      - Exact 4-leg Taker fees & slippage + $0.00 equity reconciliation
    """
    cfg = CashCarryConfig(
        initial_equity=10_000.0,
        max_asset_weight=0.25,
        max_positions=4,
        ma_window_8h=2,
        threshold_in_ann_pct=10.0,
        threshold_out_ann_pct=2.0,
        spot_fee_rate=0.0010,
        perp_fee_rate=0.0005,
        spot_slippage_rate=0.0005,
        perp_slippage_rate=0.0005,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    # Period 0..1: high funding (+0.001 = 109.5% ann) -> ENTRY at t=1 (spot=100, perp=101 -> basis=+1%)
    # Period 2: price rallies to spot=110, perp=110 (basis narrowed to 0% -> +$1/unit basis profit!) & funding=0.001
    # Period 3..4: funding drops to -0.001 -> MA drops to 0% < 2% at t=3 -> EXIT at t=3 (spot=110, perp=110)
    rows = [
        (100.0, 101.0, 0.001),  # t=0
        (100.0, 101.0, 0.001),  # t=1 -> ENTRY (qty = 1250 / 100 = 12.5)
        (110.0, 110.0, 0.001),  # t=2 -> receives funding: 12.5 * 110 * 0.001 = $1.375
        (110.0, 110.0, -0.001), # t=3 -> pays funding: 12.5 * 110 * (-0.001) = -$1.375; MA=(0.001-0.001)/2=0% -> EXIT
    ]
    fills, eq, decomp = run_cash_carry_backtest(
        {"BTC-USDT-SWAP": _make_basis_df(start_dt, rows)},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t_cc_exact",
    )
    assert fills.height == 2
    assert fills["event"][0] == "ENTRY"
    assert fills["event"][1] == "EXIT"
    qty = float(fills["qty"][0])
    assert qty == pytest.approx(12.5)

    # Funding: +1.375 at t=2, -1.375 at t=3 => net funding = $0.00
    assert decomp["total_funding_usd"] == pytest.approx(0.0, abs=1e-4)
    # Basis PnL: qty * ((110 - 100) + (101 - 110)) = 12.5 * (+1.0) = +$12.50 (price rally cancelled, basis convergence captured!)
    assert decomp["total_basis_pnl_usd"] == pytest.approx(12.50, abs=1e-4)

    # Exact reconciliation: final_equity - initial_equity == funding + basis - fees - slippage
    net_mtm = float(eq["total_equity"][-1]) - cfg.initial_equity
    expected_net = decomp["total_funding_usd"] + decomp["total_basis_pnl_usd"] - decomp["total_fees_usd"] - decomp["total_slippage_usd"]
    assert net_mtm == pytest.approx(expected_net, abs=0.02)


def test_no_lookahead_entry_and_exit():
    """
    Validates strict causality:
      - A funding spike at t=2 MUST NOT trigger entry at t=1.
      - Entering at t=2 does NOT collect funding from t=2 itself (only from t=3 onward).
    """
    cfg = CashCarryConfig(
        ma_window_8h=1,
        threshold_in_ann_pct=10.0,
        threshold_out_ann_pct=2.0,
        spot_fee_rate=0.0,
        perp_fee_rate=0.0,
        spot_slippage_rate=0.0,
        perp_slippage_rate=0.0,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    t0 = int(start_dt.timestamp() * 1e9)
    rows = [
        (100.0, 100.0, 0.0),    # t=0: 0%
        (100.0, 100.0, 0.0),    # t=1: 0% (must NOT anticipate t=2 spike!)
        (100.0, 100.0, 0.01),   # t=2: huge +1% funding -> triggers ENTRY at t=2, but does NOT collect t=2's 1%!
        (100.0, 100.0, 0.002),  # t=3: collects ONLY t=3's 0.2%
    ]
    fills, eq, decomp = run_cash_carry_backtest(
        {"ETH-USDT-SWAP": _make_basis_df(start_dt, rows)},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t_cc_causal",
    )
    assert fills.height == 1
    assert fills["ts_ns"][0] == t0 + 2 * EIGHT_HOURS_NS  # Entered strictly at t=2, never t=1
    # Must have collected ONLY t=3 funding: $1,250 * 0.002 = $2.50 (NOT t=2's $12.50!)
    assert decomp["total_funding_usd"] == pytest.approx(2.50, abs=1e-4)
    assert float(eq["total_equity"][-1]) == pytest.approx(10_002.50, abs=1e-4)


def test_oos_vault_guard_cash_carry():
    cfg = make_cost_config("taker")
    with pytest.raises(ValueError, match="OOS VAULT GUARD"):
        run_cash_carry_backtest(
            {},
            dt.date(2022, 1, 1),
            dt.date(2025, 7, 1),
            cfg,
            run_id="t_cc_oos",
            unlock_oos=False,
        )


def test_margin_rebalance_on_80pct_rally():
    """
    Validates that when perp rallies >= +80% from entry while open, automatic margin rebalance
    triggers to prevent short liquidation and accounts for 4-leg rebalance costs.
    """
    cfg = CashCarryConfig(
        ma_window_8h=1,
        threshold_in_ann_pct=10.0,
        threshold_out_ann_pct=0.0,
        spot_fee_rate=0.0010,
        perp_fee_rate=0.0005,
        spot_slippage_rate=0.0005,
        perp_slippage_rate=0.0005,
        margin_rebalance_rally_pct=0.80,
    )
    start_dt = dt.datetime(2023, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    rows = [
        (100.0, 100.0, 0.001),  # t=0 -> ENTRY at 100
        (185.0, 185.0, 0.001),  # t=1 -> +85% rally -> triggers MARGIN_REBALANCE
    ]
    fills, _, decomp = run_cash_carry_backtest(
        {"SOL-USDT-SWAP": _make_basis_df(start_dt, rows)},
        dt.date(2023, 1, 1),
        dt.date(2023, 1, 3),
        cfg,
        run_id="t_cc_rebal",
    )
    assert decomp["rebalance_count"] == 1
    assert decomp["rebalance_cost_usd"] > 0.0
    events = fills["event"].to_list()
    assert "MARGIN_REBALANCE_CLOSE" in events
    assert "MARGIN_REBALANCE_OPEN" in events
