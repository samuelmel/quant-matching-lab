"""Surgical MAE / MFE Diagnostic (Rota 1) strictly on the 60-day development window
(2026-09-25 .. 2026-11-23), keeping the last 30 days (2026-11-24 .. 2026-12-23)
100% locked as an untouched OOS vault.

Measures MFE (Maximum Favorable Excursion) and MAE (Maximum Adverse Excursion)
at horizons of 4, 8, and 12 Dollar Bars, both in bps and in multiples of ATR_12,
using real bar high/low/close (plus tick-accurate entry close_raw).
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
    if not engine_dll.exists():
        subprocess.run(
            ["dotnet", "build", str(repo_root / "services" / "engine" / "src" / "QuantEngine.csproj"), "-c", "Release"],
            cwd=repo_root,
            check=True,
        )

    all_dates = sorted(set(warmup_dates + dev_dates))
    print(f"[mae_mfe] Exporting causal DollarBars for {len(all_dates)} dev/warmup days ({all_dates[0]}..{all_dates[-1]})...")
    subprocess.run(
        [
            "dotnet",
            str(engine_dll),
            "export-bars",
            "--symbol",
            symbol,
            "--dates",
            ",".join(all_dates),
            "--config-dir",
            str(config_dir),
            "--data-dir",
            str(data_dir),
        ],
        cwd=repo_root,
        check=True,
    )


def run_mae_mfe(
    symbol: str,
    dev_start: str,
    dev_end: str,
    config_dir: Path,
    data_dir: Path,
) -> dict:
    if dev_end >= OOS_VAULT_START:
        raise ValueError(f"OOS VAULT VIOLATION: dev_end={dev_end} overlaps locked OOS vault >= {OOS_VAULT_START}!")

    repo_root = Path(__file__).resolve().parents[2]
    with open(config_dir / "instruments.yaml", "r", encoding="utf-8") as f:
        inst = yaml.safe_load(f)["instruments"][symbol]
    ps = float(inst["price_scale"])

    d0 = date_cls.fromisoformat(dev_start)
    d1 = date_cls.fromisoformat(dev_end)
    dev_dates = [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]
    warmup_dates = [(d0 - timedelta(days=i)).isoformat() for i in range(7, 0, -1)]

    ensure_dev_bars(repo_root, symbol, warmup_dates, dev_dates, config_dir, data_dir)

    parts = [
        pl.read_parquet(data_dir / "bars" / f"symbol={symbol}" / f"date={d}" / "bars.parquet")
        for d in dev_dates
    ]
    df = pl.concat(parts, how="vertical").sort("ts_close_ns")

    close = df["close_raw"].to_numpy().astype(np.float64) / ps
    high = df["high_raw"].to_numpy().astype(np.float64) / ps
    low = df["low_raw"].to_numpy().astype(np.float64) / ps
    atr12 = df["atr_12_f64"].to_numpy().astype(np.float64)
    sig = df["primary_signal"].to_numpy().astype(np.int32)

    n = len(close)
    horizons = [4, 8, 12]
    report: dict = {
        "symbol": symbol,
        "dev_window": [dev_start, dev_end],
        "oos_vault_locked_from": OOS_VAULT_START,
        "total_dollar_bars": n,
        "horizons": {},
    }

    for h in horizons:
        mfe_bps_all, mae_bps_all, ret_bps_all = [], [], []
        mfe_atr_all, mae_atr_all = [], []
        mfe_bps_long, mae_bps_long = [], []
        mfe_bps_short, mae_bps_short = [], []
        winner_mae_atr = []

        for i in range(n - h):
            s = int(sig[i])
            if s == 0:
                continue
            entry = close[i]
            atr = atr12[i]
            if entry <= 0 or atr <= 0:
                continue

            win_hi = float(np.max(high[i + 1 : i + h + 1]))
            win_lo = float(np.min(low[i + 1 : i + h + 1]))
            end_px = close[i + h]

            if s > 0:
                mfe = max(0.0, win_hi - entry)
                mae = max(0.0, entry - win_lo)
                ret = end_px - entry
                mfe_bps_long.append(mfe / entry * 10_000.0)
                mae_bps_long.append(mae / entry * 10_000.0)
            else:
                mfe = max(0.0, entry - win_lo)
                mae = max(0.0, win_hi - entry)
                ret = entry - end_px
                mfe_bps_short.append(mfe / entry * 10_000.0)
                mae_bps_short.append(mae / entry * 10_000.0)

            mfe_bps = mfe / entry * 10_000.0
            mae_bps = mae / entry * 10_000.0
            ret_bps = ret / entry * 10_000.0

            mfe_bps_all.append(mfe_bps)
            mae_bps_all.append(mae_bps)
            ret_bps_all.append(ret_bps)
            mfe_atr_all.append(mfe / atr)
            mae_atr_all.append(mae / atr)

            if ret > 0:
                winner_mae_atr.append(mae / atr)

        mfe_b = np.array(mfe_bps_all)
        mae_b = np.array(mae_bps_all)
        ret_b = np.array(ret_bps_all)
        mfe_a = np.array(mfe_atr_all)
        mae_a = np.array(mae_atr_all)
        win_mae_a = np.array(winner_mae_atr) if winner_mae_atr else np.array([0.0])

        report["horizons"][f"{h}_bars"] = {
            "n_signals": int(len(mfe_b)),
            "n_long": int(len(mfe_bps_long)),
            "n_short": int(len(mfe_bps_short)),
            "pct_positive_close": round(float(100.0 * np.mean(ret_b > 0)), 2) if len(ret_b) else 0.0,
            "mean_close_return_bps": round(float(np.mean(ret_b)), 2) if len(ret_b) else 0.0,
            "median_close_return_bps": round(float(np.median(ret_b)), 2) if len(ret_b) else 0.0,
            "mfe_bps_median": round(float(np.median(mfe_b)), 2) if len(mfe_b) else 0.0,
            "mae_bps_median": round(float(np.median(mae_b)), 2) if len(mae_b) else 0.0,
            "mfe_to_mae_median_ratio": round(float(np.median(mfe_b) / max(1e-9, np.median(mae_b))), 3) if len(mfe_b) else 0.0,
            "mfe_atr_median": round(float(np.median(mfe_a)), 3) if len(mfe_a) else 0.0,
            "mfe_atr_p75": round(float(np.percentile(mfe_a, 75)), 3) if len(mfe_a) else 0.0,
            "pct_reaching_2_0_atr": round(float(100.0 * np.mean(mfe_a >= 2.0)), 2) if len(mfe_a) else 0.0,
            "pct_reaching_1_5_atr": round(float(100.0 * np.mean(mfe_a >= 1.5)), 2) if len(mfe_a) else 0.0,
            "pct_reaching_1_0_atr": round(float(100.0 * np.mean(mfe_a >= 1.0)), 2) if len(mfe_a) else 0.0,
            "mae_atr_median": round(float(np.median(mae_a)), 3) if len(mae_a) else 0.0,
            "pct_hitting_1_0_atr_sl": round(float(100.0 * np.mean(mae_a >= 1.0)), 2) if len(mae_a) else 0.0,
            "winners_mae_atr_p70": round(float(np.percentile(win_mae_a, 70)), 3),
            "winners_mae_atr_p80": round(float(np.percentile(win_mae_a, 80)), 3),
            "long_mfe_vs_mae_median_bps": [
                round(float(np.median(mfe_bps_long)), 2) if mfe_bps_long else 0.0,
                round(float(np.median(mae_bps_long)), 2) if mae_bps_long else 0.0,
            ],
            "short_mfe_vs_mae_median_bps": [
                round(float(np.median(mfe_bps_short)), 2) if mfe_bps_short else 0.0,
                round(float(np.median(mae_bps_short)), 2) if mae_bps_short else 0.0,
            ],
        }

    out_path = data_dir / "models" / f"mae_mfe_dev60d_{symbol}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Rota 1: Surgical MAE/MFE Diagnostic on 60d Dev Window (OOS Vault Locked)")
    parser.add_argument("--symbol", default="ETHUSDT_PERP")
    parser.add_argument("--dev-start", default="2026-09-25")
    parser.add_argument("--dev-end", default="2026-11-23")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    run_mae_mfe(
        symbol=args.symbol,
        dev_start=args.dev_start,
        dev_end=args.dev_end,
        config_dir=Path(args.config_dir),
        data_dir=Path(args.data_dir),
    )


if __name__ == "__main__":
    main()
