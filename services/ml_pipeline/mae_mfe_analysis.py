"""Surgical MAE / MFE Diagnostic (Rota 1 — Non-Overlapping & Contrarian Winners MAE)
strictly on the 60-day development window (2026-09-25 .. 2026-11-23),
keeping >= 2026-11-24 locked and spending zero trials (N unchanged).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date as date_cls, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

OOS_VAULT_START = "2026-11-24"


def ensure_dev_bars(
    repo_root: Path,
    symbol: str,
    warmup_dates: list[str],
    dev_dates: list[str],
    config_dir: Path,
    data_dir: Path,
) -> None:
    missing = [
        d for d in dev_dates
        if not (data_dir / "bars" / f"symbol={symbol}" / f"date={d}" / "bars.parquet").exists()
    ]
    if not missing:
        return

    engine_dll = repo_root / "services" / "engine" / "src" / "bin" / "Release" / "net10.0" / "QuantEngine.dll"
    all_dates = sorted(set(warmup_dates + dev_dates))
    subprocess.run(
        [
            "dotnet", str(engine_dll), "export-bars",
            "--symbol", symbol,
            "--dates", ",".join(all_dates),
            "--config-dir", str(config_dir),
            "--data-dir", str(data_dir),
        ],
        cwd=repo_root,
        check=True,
    )


def analyze_direction(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr12: np.ndarray,
    sig: np.ndarray,
    horizon: int,
    contrarian: bool,
    non_overlapping: bool,
) -> dict:
    n = len(close)
    mfe_bps_all, mae_bps_all, ret_bps_all = [], [], []
    mfe_atr_all, mae_atr_all = [], []
    winner_mae_atr = []
    mfe_bps_long, mae_bps_long, ret_bps_long = [], [], []
    mfe_bps_short, mae_bps_short, ret_bps_short = [], [], []

    next_allowed_idx = 0
    for i in range(n - horizon):
        if non_overlapping and i < next_allowed_idx:
            continue
        raw_s = int(sig[i])
        if raw_s == 0:
            continue
        s = -raw_s if contrarian else raw_s
        entry = close[i]
        atr = atr12[i]
        if entry <= 0 or atr <= 0:
            continue

        if non_overlapping:
            next_allowed_idx = i + horizon

        win_hi = float(np.max(high[i + 1 : i + horizon + 1]))
        win_lo = float(np.min(low[i + 1 : i + horizon + 1]))
        end_px = close[i + horizon]

        if s > 0:
            mfe = max(0.0, win_hi - entry)
            mae = max(0.0, entry - win_lo)
            ret = end_px - entry
            mfe_bps_long.append(mfe / entry * 10_000.0)
            mae_bps_long.append(mae / entry * 10_000.0)
            ret_bps_long.append(ret / entry * 10_000.0)
        else:
            mfe = max(0.0, entry - win_lo)
            mae = max(0.0, win_hi - entry)
            ret = entry - end_px
            mfe_bps_short.append(mfe / entry * 10_000.0)
            mae_bps_short.append(mae / entry * 10_000.0)
            ret_bps_short.append(ret / entry * 10_000.0)

        mfe_bps_all.append(mfe / entry * 10_000.0)
        mae_bps_all.append(mae / entry * 10_000.0)
        ret_bps_all.append(ret / entry * 10_000.0)
        mfe_atr_all.append(mfe / atr)
        mae_atr_all.append(mae / atr)

        if ret > 0:
            winner_mae_atr.append(mae / atr)

    mfe_b = np.array(mfe_bps_all)
    mae_b = np.array(mae_bps_all)
    ret_b = np.array(ret_bps_all)
    mfe_a = np.array(mfe_atr_all)
    mae_a = np.array(mae_atr_all)
    win_mae = np.array(winner_mae_atr) if winner_mae_atr else np.array([0.0])

    return {
        "n_events": int(len(ret_b)),
        "n_long": int(len(ret_bps_long)),
        "n_short": int(len(ret_bps_short)),
        "pct_positive_close": round(float(100.0 * np.mean(ret_b > 0)), 2) if len(ret_b) else 0.0,
        "mean_close_return_bps": round(float(np.mean(ret_b)), 2) if len(ret_b) else 0.0,
        "median_close_return_bps": round(float(np.median(ret_b)), 2) if len(ret_b) else 0.0,
        "mfe_bps_median": round(float(np.median(mfe_b)), 2) if len(mfe_b) else 0.0,
        "mae_bps_median": round(float(np.median(mae_b)), 2) if len(mae_b) else 0.0,
        "mfe_to_mae_median_ratio": round(float(np.median(mfe_b) / max(1e-9, np.median(mae_b))), 3) if len(mfe_b) else 0.0,
        "mfe_atr_p50": round(float(np.percentile(mfe_a, 50)), 3) if len(mfe_a) else 0.0,
        "mfe_atr_p75": round(float(np.percentile(mfe_a, 75)), 3) if len(mfe_a) else 0.0,
        "pct_reaching_1_5_atr": round(float(100.0 * np.mean(mfe_a >= 1.5)), 2) if len(mfe_a) else 0.0,
        "pct_reaching_2_0_atr": round(float(100.0 * np.mean(mfe_a >= 2.0)), 2) if len(mfe_a) else 0.0,
        "mae_atr_all_p50": round(float(np.percentile(mae_a, 50)), 3) if len(mae_a) else 0.0,
        "winners_count": int(len(winner_mae_atr)),
        "winners_mae_atr_p50": round(float(np.percentile(win_mae, 50)), 3),
        "winners_mae_atr_p75": round(float(np.percentile(win_mae, 75)), 3),
        "winners_mae_atr_p80": round(float(np.percentile(win_mae, 80)), 3),
        "winners_mae_atr_p85": round(float(np.percentile(win_mae, 85)), 3),
        "long_mean_ret_bps": round(float(np.mean(ret_bps_long)), 2) if ret_bps_long else 0.0,
        "short_mean_ret_bps": round(float(np.mean(ret_bps_short)), 2) if ret_bps_short else 0.0,
    }


def run_mae_mfe(symbol: str, dev_start: str, dev_end: str, config_dir: Path, data_dir: Path) -> dict:
    if dev_end >= OOS_VAULT_START:
        raise ValueError(f"OOS VAULT VIOLATION: dev_end={dev_end} >= {OOS_VAULT_START}")

    repo_root = Path(__file__).resolve().parents[2]
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        inst = yaml.safe_load(f)["instruments"][symbol]
    ps = float(inst["price_scale"])

    d0 = date_cls.fromisoformat(dev_start)
    d1 = date_cls.fromisoformat(dev_end)
    dev_dates = [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]
    warmup_dates = [(d0 - timedelta(days=i)).isoformat() for i in range(7, 0, -1)]

    ensure_dev_bars(repo_root, symbol, warmup_dates, dev_dates, config_dir, data_dir)

    df = pl.concat(
        [pl.read_parquet(data_dir / "bars" / f"symbol={symbol}" / f"date={d}" / "bars.parquet") for d in dev_dates],
        how="vertical",
    ).sort("ts_close_ns")

    close = df["close_raw"].to_numpy().astype(np.float64) / ps
    high = df["high_raw"].to_numpy().astype(np.float64) / ps
    low = df["low_raw"].to_numpy().astype(np.float64) / ps
    atr12 = df["atr_12_f64"].to_numpy().astype(np.float64)
    sig = df["primary_signal"].to_numpy().astype(np.int32)

    report: dict = {
        "symbol": symbol,
        "dev_window": [dev_start, dev_end],
        "total_dollar_bars": len(close),
        "raw_overlapping_signals": int(np.sum(sig != 0)),
        "contrarian_non_overlapping": {},
    }

    for h in [4, 8, 12]:
        report["contrarian_non_overlapping"][f"{h}_bars"] = analyze_direction(
            close, high, low, atr12, sig, horizon=h, contrarian=True, non_overlapping=True
        )

    out_path = data_dir / "models" / f"mae_mfe_non_overlapping_dev60d_{symbol}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-Overlapping Contrarian MAE/MFE Diagnostic on 60d Dev Window")
    parser.add_argument("--symbol", default="ETHUSDT_PERP")
    parser.add_argument("--dev-start", default="2026-09-25")
    parser.add_argument("--dev-end", default="2026-11-23")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    run_mae_mfe(args.symbol, args.dev_start, args.dev_end, Path(args.config_dir), Path(args.data_dir))


if __name__ == "__main__":
    main()
