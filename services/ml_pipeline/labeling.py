"""Triple Barrier Method labeling aligned with Strategy.cs."""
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
    return 0.0002


def apply_triple_barrier(
    df: pl.DataFrame,
    inst_cfg: dict[str, Any],
    k1_tp: float = 2.0,
    k2_sl: float = 1.5,
    max_hold_s: int = 60,
) -> pl.DataFrame:
    """
    Mirrors Strategy.cs Triple Barrier exits:
      - Upper barrier (TP): +round_trip_cost + k1_tp * max(realized_vol_30s, 0.0005)
      - Lower barrier (SL): -k2_sl * max(realized_vol_30s, 0.0005)
      - Vertical barrier: max_hold_s seconds
    Labels:
      +1 = Upper barrier hit first (Long signal)
      -1 = Lower barrier hit first (Short signal)
       0 = Vertical timeout / Neutral
    """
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


def load_instrument_cfg(config_dir: Path, symbol: str) -> dict[str, Any]:
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["instruments"][symbol]
