"""Rota A Multi-day Out-of-Sample Walk-Forward (DollarBars + Meta-Labeling + Trade-Through)
and Strict 4-Rule Champion vs Challenger Promotion Gate:
  1. Total Fills >= 50
  2. Net PnL > 0 AND Net PnL > Champion Net PnL
  3. Concatenated OOS DSR >= 0.95 (using persistent trials_counter.json)
  4. Max Drawdown MTM <= max_allowed_dd_bps (default 300 bps)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import date as date_cls, datetime, timedelta, timezone
from pathlib import Path

from report import generate_concatenated_oos_report, get_and_increment_trials_counter
from trainer import train_bars_meta_model


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"[cmd] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def evaluate_promotion_gate(
    chall_oos: dict,
    champ_oos: dict | None,
    min_fills: int = 50,
    min_dsr: float = 0.95,
    max_dd_bps: int = 300,
) -> tuple[bool, str]:
    """Strict 4-rule statistical promotion gate preventing overfitting / lucky small samples."""
    fills = int(chall_oos.get("total_fills", 0))
    net_pnl = float(chall_oos.get("net_pnl", 0.0))
    dsr = float(chall_oos.get("deflated_sharpe_ratio", 0.0))
    dd = int(chall_oos.get("max_drawdown_bps_mtm", 0))

    if fills < min_fills:
        return (False, f"REJECTED: Total Fills ({fills}) < {min_fills} minimum sample size.")
    if dd > max_dd_bps:
        return (False, f"REJECTED: Max Drawdown MTM ({dd} bps) > {max_dd_bps} bps limit.")
    if net_pnl <= 0.0:
        return (False, f"REJECTED: OOS Net PnL ({net_pnl:.6f}) <= 0.")
    if dsr < min_dsr:
        return (False, f"REJECTED: Concatenated DSR ({dsr:.4f}) < {min_dsr:.2f} statistical significance threshold.")

    if champ_oos is not None:
        champ_pnl = float(champ_oos.get("net_pnl", 0.0))
        if net_pnl <= champ_pnl:
            return (False, f"KEPT CHAMPION: Challenger OOS Net PnL ({net_pnl:.6f}) did not beat Champion ({champ_pnl:.6f}).")

    return (
        True,
        f"PROMOTED: Passed all 4 gates (Fills={fills}>={min_fills}, NetPnL={net_pnl:.6f}>0, DSR={dsr:.4f}>={min_dsr}, MaxDD={dd}bps<={max_dd_bps}).",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Rota A Multi-day DollarBars Walk-Forward & Champion vs Challenger")
    parser.add_argument("--symbol", default="ETHUSDT_PERP")
    parser.add_argument("--train-days", type=int, default=21)
    parser.add_argument("--eval-days", type=int, default=9)
    parser.add_argument("--end-date", default="2026-12-23")
    parser.add_argument("--k1-tp", type=float, default=2.0)
    parser.add_argument("--k2-sl", type=float, default=1.0)
    parser.add_argument("--vertical-bars", type=int, default=4)
    parser.add_argument("--min-fills", type=int, default=50)
    parser.add_argument("--min-dsr", type=float, default=0.95)
    parser.add_argument("--max-dd-bps", type=int, default=300)
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    config_dir = (repo_root / args.config_dir).resolve()
    data_dir = (repo_root / args.data_dir).resolve()
    models_dir = data_dir / "models"

    end_d = date_cls.fromisoformat(args.end_date)
    total_days = args.train_days + args.eval_days
    all_dates = [(end_d - timedelta(days=offset)).isoformat() for offset in range(total_days - 1, -1, -1)]
    train_dates = all_dates[: args.train_days]
    eval_dates = all_dates[args.train_days :]
    warmup_dates = train_dates[-7:]

    # 1. Build Release C# engine once
    run_cmd(["dotnet", "build", str(repo_root / "services" / "engine" / "src" / "QuantEngine.csproj"), "-c", "Release"], cwd=repo_root)
    engine_dll = repo_root / "services" / "engine" / "src" / "bin" / "Release" / "net10.0" / "QuantEngine.dll"

    # 2. Ensure 100% real trades + paginated funding history downloaded for all days
    run_cmd(
        [
            sys.executable,
            str(repo_root / "services" / "connectors" / "okx_l2.py"),
            "--mode",
            "history",
            "--symbol",
            args.symbol,
            "--date",
            args.end_date,
            "--days",
            str(total_days),
            "--config-dir",
            str(config_dir),
            "--data-dir",
            str(data_dir),
        ],
        cwd=repo_root,
    )

    # 3. Export causal DollarBars across all days in chronological order (strictly non-look-ahead 7d median threshold)
    run_cmd(
        [
            "dotnet",
            str(engine_dll),
            "export-bars",
            "--symbol",
            args.symbol,
            "--dates",
            ",".join(all_dates),
            "--config-dir",
            str(config_dir),
            "--data-dir",
            str(data_dir),
        ],
        cwd=repo_root,
    )

    # 4. Increment persistent trials counter N for DSR
    n_trials = get_and_increment_trials_counter(models_dir, increment=True)

    champ_prefix = f"{args.symbol}_bars"
    chall_prefix = f"{args.symbol}_bars_challenger"
    champ_onnx = models_dir / f"{champ_prefix}.onnx"
    champ_meta = models_dir / f"{champ_prefix}.meta.json"
    chall_onnx = models_dir / f"{chall_prefix}.onnx"
    chall_meta = models_dir / f"{chall_prefix}.meta.json"

    # 5. Train Binary Meta-Labeling Challenger on train_dates
    print(f"\n=== Training Rota A Meta-Model Challenger on {len(train_dates)} days ({train_dates[0]}..{train_dates[-1]}) ===")
    train_meta = train_bars_meta_model(
        symbol=args.symbol,
        dates=train_dates,
        config_dir=config_dir,
        data_dir=data_dir,
        k1_tp=args.k1_tp,
        k2_sl=args.k2_sl,
        vertical_bars=args.vertical_bars,
        out_prefix=chall_prefix,
    )

    # 6. Replay Challenger strictly OUT-OF-SAMPLE on eval_dates with Trade-Through execution
    print(f"\n=== Replaying Challenger OUT-OF-SAMPLE on {len(eval_dates)} days ({eval_dates[0]}..{eval_dates[-1]}) ===")
    chall_run_base = f"bars_chall_{n_trials}"
    run_cmd(
        [
            "dotnet",
            str(engine_dll),
            "replay-bars",
            "--symbol",
            args.symbol,
            "--warmup-dates",
            ",".join(warmup_dates),
            "--dates",
            ",".join(eval_dates),
            "--run-id",
            chall_run_base,
            "--model-prefix",
            chall_prefix,
            "--config-dir",
            str(config_dir),
            "--data-dir",
            str(data_dir),
        ],
        cwd=repo_root,
    )
    chall_run_ids = [f"{chall_run_base}_{d.replace('-', '')}" for d in eval_dates]
    chall_oos = generate_concatenated_oos_report(
        run_ids=chall_run_ids,
        symbol=args.symbol,
        config_dir=config_dir,
        data_dir=data_dir,
        n_trials=n_trials,
        increment_counter=False,
        print_json=False,
    )

    # 7. Replay existing Champion if present
    champ_oos = None
    if champ_onnx.exists() and champ_meta.exists():
        print(f"\n=== Replaying Existing Champion OUT-OF-SAMPLE on {len(eval_dates)} days ===")
        champ_run_base = f"bars_champ_{n_trials}"
        run_cmd(
            [
                "dotnet",
                str(engine_dll),
                "replay-bars",
                "--symbol",
                args.symbol,
                "--warmup-dates",
                ",".join(warmup_dates),
                "--dates",
                ",".join(eval_dates),
                "--run-id",
                champ_run_base,
                "--model-prefix",
                champ_prefix,
                "--config-dir",
                str(config_dir),
                "--data-dir",
                str(data_dir),
            ],
            cwd=repo_root,
        )
        champ_run_ids = [f"{champ_run_base}_{d.replace('-', '')}" for d in eval_dates]
        champ_oos = generate_concatenated_oos_report(
            run_ids=champ_run_ids,
            symbol=args.symbol,
            config_dir=config_dir,
            data_dir=data_dir,
            n_trials=n_trials,
            increment_counter=False,
            print_json=False,
        )

    promoted, reason = evaluate_promotion_gate(
        chall_oos, champ_oos, min_fills=args.min_fills, min_dsr=args.min_dsr, max_dd_bps=args.max_dd_bps
    )

    if promoted:
        shutil.copy2(chall_onnx, champ_onnx)
        shutil.copy2(chall_meta, champ_meta)

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "rota_a_dollar_bars_meta_labeling",
        "symbol": args.symbol,
        "n_trials": n_trials,
        "train_dates": [train_dates[0], train_dates[-1], len(train_dates)],
        "eval_dates": eval_dates,
        "train_meta": {
            "class_counts": train_meta["class_counts"],
            "wf_mean_acc": round(train_meta["walk_forward_mean_acc"], 4),
            "wf_mean_auc": round(train_meta["walk_forward_mean_auc"], 4),
        },
        "promoted": promoted,
        "decision_reason": reason,
        "champion_oos": champ_oos,
        "challenger_oos": chall_oos,
    }

    with open(models_dir / "champion_challenger_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(audit) + "\n")

    print("\n================ ROTA A: CHAMPION vs CHALLENGER SUMMARY ================")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
