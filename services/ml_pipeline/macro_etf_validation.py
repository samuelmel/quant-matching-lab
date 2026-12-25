#!/usr/bin/env python3
"""
Passo 1 — Validação Cega do Motor Congelado v1 em Universo Virgem (6 ETFs Macro, 12 Anos: 2015-2026).

Executa EXATAMENTE os parâmetros congelados da v1 (N=20, EMA=50, ATR=14, init=2.0, trail=4.0,
risk=0.75%, max_asset=35%, max_lev=1.0x, heat<=4.0%, liq_30d>=$50M, Spot Long-Only,
fee=10bps/lado, slippage=5/10bps) sobre 6 ETFs macro descorrelacionados com histórico ajustado
(splits + dividendos): SPY, TLT, GLD, USO, UUP, EEM.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import polars as pl
from scipy import stats

from trend_portfolio_backtester import (
    DAY_NS,
    BacktestConfig,
    run_portfolio_backtest,
    save_backtest_results,
)
from trend_report import (
    _benchmark_metrics_from_equity,
    evaluate_run_duckdb,
)

MACRO_BASKET = ["SPY", "TLT", "GLD", "USO", "UUP", "EEM"]
BARS_PER_YEAR_ETF = 252.0


def fetch_yahoo_daily_adjusted(ticker: str, start_date: dt.date, end_date: dt.date, data_dir: Path, force: bool = False) -> pl.DataFrame:
    out_dir = data_dir / "raw" / "macro_etfs_1d" / f"symbol={ticker}"
    out_file = out_dir / "candles_1d.parquet"
    if out_file.exists() and not force:
        return pl.read_parquet(out_file)

    p1 = int(dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp())
    p2 = int((dt.datetime(end_date.year, end_date.month, end_date.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    res = payload["chart"]["result"][0]
    timestamps = res["timestamp"]
    quote = res["indicators"]["quote"][0]
    adjclose = res["indicators"]["adjclose"][0]["adjclose"]

    rows = []
    for ts, o, h, l, c, v, ac in zip(
        timestamps, quote["open"], quote["high"], quote["low"], quote["close"], quote["volume"], adjclose
    ):
        if None in (ts, o, h, l, c, v, ac) or c <= 0 or ac <= 0 or o <= 0 or h <= 0 or l <= 0:
            continue
        adj_factor = float(ac) / float(c)
        # Normalize to UTC midnight of the trading day
        d_utc = dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).date()
        day_open_ns = int(dt.datetime(d_utc.year, d_utc.month, d_utc.day, tzinfo=dt.timezone.utc).timestamp() * 1e9)
        vol_quote_usd = float(c) * float(v)  # Actual dollar volume traded on that day
        rows.append(
            (
                day_open_ns,
                day_open_ns + DAY_NS,
                float(o) * adj_factor,
                float(h) * adj_factor,
                float(l) * adj_factor,
                float(ac),
                float(v),
                vol_quote_usd,
            )
        )

    df = (
        pl.DataFrame(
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
        .unique(subset=["ts_open_ns"], keep="last")
        .sort("ts_open_ns")
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, out_file)
    return df


def compute_macro_benchmarks(
    candles_1d: Dict[str, pl.DataFrame],
    start_date: dt.date,
    end_date: dt.date,
    initial_equity: float = 10_000.0,
    spot_fee_rate: float = 0.0010,
) -> Dict[str, Any]:
    s_ns = int(dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp() * 1e9)
    e_excl_ns = int(
        (dt.datetime(end_date.year, end_date.month, end_date.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp() * 1e9
    )

    all_ts_set = set()
    sym_open0: Dict[str, float] = {}
    sym_close_map: Dict[str, Dict[int, float]] = {}

    for sym, raw_df in sorted(candles_1d.items()):
        df = raw_df.filter((raw_df["ts_open_ns"] >= s_ns) & (raw_df["ts_open_ns"] < e_excl_ns)).sort("ts_open_ns")
        if df.height == 0:
            continue
        sym_open0[sym] = float(df["open"][0])
        cmap: Dict[int, float] = {}
        for ts_c, cl in zip(df["ts_close_ns"].to_list(), df["close"].to_list()):
            t_int = int(ts_c)
            cmap[t_int] = float(cl)
            all_ts_set.add(t_int)
        sym_close_map[sym] = cmap

    timeline = sorted(all_ts_set)
    ts_arr = np.array(timeline, dtype=np.int64)
    net_entry_capital = initial_equity * (1.0 - spot_fee_rate)

    # 1. Buy & Hold SPY
    spy_qty = net_entry_capital / sym_open0["SPY"]
    last_spy = sym_open0["SPY"]
    spy_eq = np.empty(len(timeline), dtype=np.float64)
    for i, t in enumerate(timeline):
        last_spy = sym_close_map["SPY"].get(t, last_spy)
        spy_eq[i] = spy_qty * last_spy

    # 2. Buy & Hold Equal-Weight 6 Macro ETFs
    valid_syms = sorted(sym_open0.keys())
    alloc = net_entry_capital / float(len(valid_syms))
    qtys = {s: alloc / sym_open0[s] for s in valid_syms}
    last_px = {s: sym_open0[s] for s in valid_syms}
    basket_eq = np.empty(len(timeline), dtype=np.float64)
    for i, t in enumerate(timeline):
        tot = 0.0
        for s in valid_syms:
            last_px[s] = sym_close_map[s].get(t, last_px[s])
            tot += qtys[s] * last_px[s]
        basket_eq[i] = tot

    return {
        "buy_and_hold_spy": _benchmark_metrics_from_equity(spy_eq, ts_arr, initial_equity, bars_per_year=BARS_PER_YEAR_ETF),
        "buy_and_hold_equal_weight_6": _benchmark_metrics_from_equity(basket_eq, ts_arr, initial_equity, bars_per_year=BARS_PER_YEAR_ETF),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind Validation of Frozen v1 Engine on 6 Macro ETFs (2015-2026)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    warmup_start = dt.date(2014, 9, 1)
    eval_start = dt.date(2015, 1, 1)
    eval_end = dt.date(2026, 12, 23)

    candles: Dict[str, pl.DataFrame] = {}
    funding: Dict[str, pl.DataFrame] = {}
    empty_f = pl.DataFrame(schema={"ts_funding_ns": pl.Int64, "funding_rate": pl.Float64})
    data_stats: Dict[str, Any] = {}

    for sym in MACRO_BASKET:
        df = fetch_yahoo_daily_adjusted(sym, warmup_start, eval_end, data_dir, force=args.force_download)
        candles[sym] = df
        funding[sym] = empty_f
        med_vol = float(df["vol_quote"].median())
        pct_ge_50m = float((df["vol_quote"] >= 50_000_000.0).mean() * 100.0)
        data_stats[sym] = {
            "trading_days": df.height,
            "median_daily_vol_musd": round(med_vol / 1e6, 1),
            "pct_days_vol_ge_50m": round(pct_ge_50m, 1),
        }

    # Exact frozen v1 configuration (ZERO parameter changes!)
    cfg = BacktestConfig(
        timeframe="1D",
        donchian_n=20,
        ema_len=50,
        atr_len=14,
        init_stop_atr=2.0,
        trail_atr=4.0,
        initial_equity=10_000.0,
        risk_per_trade_pct=0.0075,
        max_asset_weight=0.35,
        max_gross_leverage=1.0,
        max_portfolio_heat_pct=0.04,
        min_daily_vol_usd=50_000_000.0,
        liquidity_lookback_bars=30,
        taker_fee_rate=0.0010,
        entry_slippage_rate=0.0005,
        exit_slippage_rate=0.0010,
        allow_short=False,
        enable_funding=False,
    )

    tc_path = data_dir / "models" / "trials_counter.json"
    n_trials = int(json.loads(tc_path.read_text()).get("n_trials", 1)) if tc_path.exists() else 1
    n_trials += 1
    tc_path.write_text(json.dumps({"n_trials": n_trials}, indent=2) + "\n")

    run_id = "virgin_macro_etf_1d_n20_t40"
    fills_df, eq_df = run_portfolio_backtest(
        candles, funding, eval_start, eval_end, cfg, run_id=run_id, unlock_oos=True
    )
    save_backtest_results(run_id, data_dir, fills_df, eq_df)

    periods = [
        (str(yr), dt.datetime(yr, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(yr + 1, 1, 1, tzinfo=dt.timezone.utc))
        for yr in range(2015, 2027)
    ]
    rep = evaluate_run_duckdb(
        run_id, data_dir, n_trials=n_trials, initial_equity=cfg.initial_equity, bars_per_year=BARS_PER_YEAR_ETF, periods=periods
    )

    # One-sided t-test & 10k Bootstrap CI on per-trade Gross PnL
    con = duckdb.connect()
    fills_path = data_dir / "results" / f"run_id={run_id}" / "fills.parquet"
    gross_list = [
        r[0]
        for r in con.execute(
            f"SELECT gross_pnl_usd FROM read_parquet('{fills_path}') WHERE event='STOP_EXIT' ORDER BY ts_ns"
        ).fetchall()
    ]
    g_arr = np.array(gross_list, dtype=np.float64)
    n_tr = len(g_arr)
    mean_g = float(g_arr.mean()) if n_tr > 0 else 0.0
    std_g = float(g_arr.std(ddof=1)) if n_tr >= 2 else 0.0
    se_g = std_g / math.sqrt(n_tr) if n_tr >= 2 else 0.0
    t_stat = mean_g / se_g if se_g > 0 else 0.0
    p_val = float(stats.t.sf(t_stat, df=max(1, n_tr - 1)))
    rng = np.random.default_rng(42)
    boot_means = g_arr[rng.integers(0, n_tr, size=(10_000, n_tr))].mean(axis=1) if n_tr >= 2 else np.zeros(1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    benchmarks = compute_macro_benchmarks(candles, eval_start, eval_end, initial_equity=cfg.initial_equity, spot_fee_rate=0.0010)

    out = {
        "window": f"{eval_start}..{eval_end}",
        "data_stats": data_stats,
        "report": rep,
        "significance_gross_per_trade": {
            "trades": n_tr,
            "mean_gross_usd": round(mean_g, 2),
            "std_gross_usd": round(std_g, 2),
            "t_stat_one_sided": round(t_stat, 4),
            "p_value_one_sided": round(p_val, 6),
            "bootstrap_ci95_low": round(float(ci_low), 2),
            "bootstrap_ci95_high": round(float(ci_high), 2),
        },
        "benchmarks": benchmarks,
    }
    out_file = data_dir / "models" / "virgin_macro_etf_report.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
