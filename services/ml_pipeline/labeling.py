"""Triple Barrier Method labeling:
  - L2 feature labeling (legacy)
  - Rota A Dollar Bar Meta-Labeling with exact tick-level intra-bar TP vs SL disambiguation
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml


def estimate_round_trip_cost(inst_cfg: dict[str, Any]) -> float:
    fee_model = inst_cfg["fee_model"]
    if fee_model == "percentage_ppm":
        return (2.0 * inst_cfg.get("taker_fee_ppm", 500)) / 1_000_000.0
    return 0.0004


def apply_triple_barrier(
    df: pl.DataFrame,
    inst_cfg: dict[str, Any],
    k1_tp: float = 2.0,
    k2_sl: float = 1.5,
    max_hold_s: int = 60,
) -> pl.DataFrame:
    if df.height == 0:
        return df.with_columns(
            pl.lit(0, dtype=pl.Int8).alias("label"),
            pl.lit(0, dtype=pl.Int64).alias("t_barrier_ns"),
        )

    ts = df["ts_visible_ns"].to_numpy()
    mid = df["mid_price_f64"].to_numpy()
    vol = np.maximum(df["realized_vol_30s"].to_numpy().astype(np.float64), 0.0005)

    n = len(ts)
    rt_cost = estimate_round_trip_cost(inst_cfg)
    horizon_ns = max_hold_s * 1_000_000_000

    labels = np.zeros(n, dtype=np.int8)
    t_barrier = np.empty(n, dtype=np.int64)

    for i in range(n):
        p0 = mid[i]
        if p0 <= 0.0 or not math.isfinite(p0):
            t_barrier[i] = ts[i]
            continue

        tp_ret = rt_cost + k1_tp * vol[i]
        sl_ret = k2_sl * vol[i]
        deadline = ts[i] + horizon_ns

        lbl = 0
        end_t = ts[i]
        j = i + 1
        while j < n and ts[j] <= deadline:
            ret = (mid[j] - p0) / p0
            end_t = ts[j]
            if ret >= tp_ret:
                lbl = 1
                break
            if ret <= -sl_ret:
                lbl = -1
                break
            j += 1

        labels[i] = lbl
        t_barrier[i] = end_t

    return df.with_columns(
        pl.Series("label", labels, dtype=pl.Int8),
        pl.Series("t_barrier_ns", t_barrier, dtype=pl.Int64),
    )


def apply_dollar_bar_meta_labeling(
    bars_df: pl.DataFrame,
    trades_ts_ns: np.ndarray,
    trades_price_raw: np.ndarray,
    inst_cfg: dict[str, Any],
    k1_tp: float = 2.0,
    k2_sl: float = 1.0,
    vertical_bars: int = 4,
    entry_exec_mode: str = "maker_trade_through",
    maker_entry_ttl_s: int = 120,
    taker_slippage_bps: int = 2,
) -> pl.DataFrame:
    """
    Rota A Meta-Labeling aligned 1:1 with TradesOnlyReplayRunner (zero phantom trades):
      - Evaluates only candidate bars where primary_signal != 0 (+1 Long, -1 Short).
      - Entry verification on real ticks:
          * maker_trade_through: checks if a real trade prints strictly better than limit_px
            (px < close - tick for long, px > close + tick for short) within maker_entry_ttl_s.
            If NOT filled -> entry_filled=False (excluded from Meta-Model training!).
          * taker_market: fills on first real trade >= ts_release + taker_slippage_bps.
      - TP = actual_entry +/- max(3 * round_trip_cost, k1_tp * ATR_12)
      - SL = actual_entry -/+ k2_sl * ATR_12
      - Scans real ticks after actual fill timestamp to disambiguate SL vs TP exactly.
    """
    n = bars_df.height
    if n == 0:
        return bars_df.with_columns(
            pl.lit(0, dtype=pl.Int8).alias("meta_label"),
            pl.lit(False, dtype=pl.Boolean).alias("entry_filled"),
            pl.lit(0, dtype=pl.Int64).alias("t_barrier_ns"),
        )

    ps = int(inst_cfg["price_scale"])
    tick = int(inst_cfg["tick_size_raw"])
    order_lat_ns = int(inst_cfg.get("order_latency_ms", 25)) * 1_000_000
    rt_cost = estimate_round_trip_cost(inst_cfg)
    ttl_ns = maker_entry_ttl_s * 1_000_000_000

    ts_close = bars_df["ts_close_ns"].to_numpy()
    ts_vis = bars_df["ts_visible_ns"].to_numpy()
    close_raw = bars_df["close_raw"].to_numpy()
    atr12 = bars_df["atr_12_f64"].to_numpy()
    primary = bars_df["primary_signal"].to_numpy()

    meta_labels = np.zeros(n, dtype=np.int8)
    entry_filled = np.zeros(n, dtype=np.bool_)
    t_barrier = np.copy(ts_close)

    for i in range(n):
        sig = int(primary[i])
        if sig == 0:
            continue

        bar_close_px = int(close_raw[i])
        if bar_close_px <= 0:
            continue

        release_ns = int(ts_vis[i]) + order_lat_ns
        end_bar_idx = min(n - 1, i + vertical_bars)
        deadline_ns = int(ts_close[end_bar_idx])

        # Step 1: Verify actual entry fill on real ticks
        if entry_exec_mode == "taker_market":
            idx_rel = int(np.searchsorted(trades_ts_ns, release_ns, side="left"))
            if idx_rel >= len(trades_ts_ns) or int(trades_ts_ns[idx_rel]) > deadline_ns:
                continue
            ref_px = int(trades_price_raw[idx_rel])
            slip = max(tick, int(math.ceil(ref_px * taker_slippage_bps / 10_000.0)))
            entry_px = ref_px + slip if sig > 0 else max(tick, ref_px - slip)
            fill_idx = idx_rel + 1
            entry_filled[i] = True
        else:
            limit_px = max(tick, bar_close_px - tick) if sig > 0 else bar_close_px + tick
            lo_e = int(np.searchsorted(trades_ts_ns, release_ns, side="left"))
            hi_e = int(np.searchsorted(trades_ts_ns, release_ns + ttl_ns, side="right"))
            if lo_e >= hi_e:
                continue
            e_px = trades_price_raw[lo_e:hi_e]
            hits = np.flatnonzero(e_px < limit_px) if sig > 0 else np.flatnonzero(e_px > limit_px)
            if len(hits) == 0:
                continue  # Unfilled phantom trade -> excluded!
            fill_idx = lo_e + int(hits[0]) + 1
            entry_px = limit_px
            entry_filled[i] = True

        # Step 2: Evaluate Triple Barrier on real ticks strictly AFTER fill_idx
        min_tp_delta = int(math.ceil(entry_px * (3.0 * rt_cost)))
        atr_raw = int(round(float(atr12[i]) * ps))
        tp_delta = max(min_tp_delta, int(round(k1_tp * atr_raw)))
        sl_delta = max(tick * 2, int(round(k2_sl * atr_raw)))

        if sig > 0:
            tp_px = entry_px + tp_delta
            sl_px = max(tick, entry_px - sl_delta)
        else:
            tp_px = max(tick, entry_px - tp_delta)
            sl_px = entry_px + sl_delta

        hi = int(np.searchsorted(trades_ts_ns, deadline_ns, side="right"))
        lbl = 0
        hit_ts = deadline_ns

        if fill_idx < hi:
            win_px = trades_price_raw[fill_idx:hi]
            win_ts = trades_ts_ns[fill_idx:hi]
            if sig > 0:
                tp_hits = np.flatnonzero(win_px > tp_px)
                sl_hits = np.flatnonzero(win_px <= sl_px)
            else:
                tp_hits = np.flatnonzero(win_px < tp_px)
                sl_hits = np.flatnonzero(win_px >= sl_px)

            first_tp = int(tp_hits[0]) if len(tp_hits) > 0 else -1
            first_sl = int(sl_hits[0]) if len(sl_hits) > 0 else -1

            if first_tp >= 0 and (first_sl < 0 or first_tp < first_sl):
                lbl = 1
                hit_ts = int(win_ts[first_tp])
            elif first_sl >= 0:
                lbl = 0
                hit_ts = int(win_ts[first_sl])
            else:
                final_px = int(win_px[-1])
                ret = (final_px - entry_px) / entry_px if sig > 0 else (entry_px - final_px) / entry_px
                lbl = 1 if ret > (1.5 * rt_cost) else 0
                hit_ts = int(win_ts[-1])

        meta_labels[i] = lbl
        t_barrier[i] = hit_ts

    return bars_df.with_columns(
        pl.Series("meta_label", meta_labels, dtype=pl.Int8),
        pl.Series("entry_filled", entry_filled, dtype=pl.Boolean),
        pl.Series("t_barrier_ns", t_barrier, dtype=pl.Int64),
    )


def load_instrument_cfg(config_dir: Path, symbol: str) -> dict[str, Any]:
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["instruments"][symbol]
