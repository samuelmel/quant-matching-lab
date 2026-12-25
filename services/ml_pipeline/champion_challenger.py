"""Multi-day Out-of-Sample Walk-Forward & Champion vs Challenger automated retraining loop."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import date as date_cls, datetime, timedelta, timezone
from pathlib import Path

from report import generate_report
from trainer import train_and_export


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"[cmd] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_data_and_features(
    repo_root: Path,
    python_bin: str,
    engine_dll: Path,
    symbol: str,
    dates: list[str],
    config_dir: Path,
    data_dir: Path,
    max_rows_per_day: int,
) -> None:
    for d in dates:
        raw_l2 = data_dir / "raw" / "l2_book" / f"symbol={symbol}" / f"date={d}" / "part-000.parquet"
        if not raw_l2.exists():
            run_cmd(
                [
                    python_bin,
                    str(repo_root / "services" / "connectors" / "okx_l2.py"),
                    "--mode",
                    "history",
                    "--symbol",
                    symbol,
                    "--date",
                    d,
                    "--max-rows",
                    str(max_rows_per_day),
                    "--config-dir",
                    str(config_dir),
                    "--data-dir",
                    str(data_dir),
                ],
                cwd=repo_root,
            )

        feat_file = data_dir / "features" / f"symbol={symbol}" / f"date={d}" / "features.parquet"
        if not feat_file.exists():
            run_cmd(
                [
                    "dotnet",
                    str(engine_dll),
                    "export-features",
                    "--symbol",
                    symbol,
                    "--date",
                    d,
                    "--config-dir",
                    str(config_dir),
                    "--data-dir",
                    str(data_dir),
                ],
                cwd=repo_root,
            )


def evaluate_model_oos(
    repo_root: Path,
    engine_dll: Path,
    symbol: str,
    model_prefix: str,
    eval_dates: list[str],
    run_tag: str,
    config_dir: Path,
    data_dir: Path,
    n_trials: int,
) -> dict:
    per_day: list[dict] = []
    for d in eval_dates:
        run_id = f"{run_tag}_{d.replace('-', '')}"
        run_cmd(
            [
                "dotnet",
                str(engine_dll),
                "replay",
                "--symbol",
                symbol,
                "--date",
                d,
                "--run-id",
                run_id,
                "--model-prefix",
                model_prefix,
                "--config-dir",
                str(config_dir),
                "--data-dir",
                str(data_dir),
            ],
            cwd=repo_root,
        )
        rep = generate_report(
            run_id=run_id,
            symbol=symbol,
            config_dir=config_dir,
            data_dir=data_dir,
            n_trials=n_trials,
            print_json=False,
        )
        rep["date"] = d
        per_day.append(rep)

    total_fills = sum(r["total_fills"] for r in per_day)
    gross_pnl = sum(r["gross_pnl"] for r in per_day)
    total_fees = sum(r["total_fees"] for r in per_day)
    net_pnl = sum(r["net_pnl"] for r in per_day)
    max_dd = max((r["max_drawdown_bps_mtm"] for r in per_day), default=0)
    maker_pct = (
        sum(r["maker_pct"] * r["total_fills"] for r in per_day) / total_fills
        if total_fills > 0
        else 0.0
    )
    avg_dsr = sum(r["deflated_sharpe_ratio"] for r in per_day) / len(per_day) if per_day else 0.0

    return {
        "model_prefix": model_prefix,
        "eval_dates": eval_dates,
        "total_fills": total_fills,
        "gross_pnl": round(gross_pnl, 6),
        "total_fees": round(total_fees, 6),
        "net_pnl": round(net_pnl, 6),
        "maker_pct": round(maker_pct, 2),
        "max_drawdown_bps_mtm": max_dd,
        "mean_dsr": round(avg_dsr, 4),
        "per_day": per_day,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-day Walk-Forward (5d to 90d) & Champion vs Challenger Loop")
    parser.add_argument("--symbol", default="ETHUSDT_PERP")
    parser.add_argument("--train-dates", default=None, help="Comma-separated train dates")
    parser.add_argument("--eval-dates", default=None, help="Comma-separated out-of-sample eval dates")
    parser.add_argument("--train-days", type=int, default=None, help="Number of training days (e.g. 21 or 60)")
    parser.add_argument("--eval-days", type=int, default=None, help="Number of OOS eval days (e.g. 9 or 30)")
    parser.add_argument("--end-date", default="2026-12-23", help="End date YYYY-MM-DD when using --train-days/--eval-days")
    parser.add_argument("--k1-tp", type=float, default=2.0)
    parser.add_argument("--k2-sl", type=float, default=1.0)
    parser.add_argument("--max-hold-s", type=int, default=300)
    parser.add_argument("--max-rows-per-day", type=int, default=40_000)
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    config_dir = (repo_root / args.config_dir).resolve()
    data_dir = (repo_root / args.data_dir).resolve()

    if args.train_days and args.eval_days:
        end_d = date_cls.fromisoformat(args.end_date)
        total = args.train_days + args.eval_days
        all_dates = [(end_d - timedelta(days=offset)).isoformat() for offset in range(total - 1, -1, -1)]
        train_dates = all_dates[: args.train_days]
        eval_dates = all_dates[args.train_days :]
    elif args.train_dates and args.eval_dates:
        train_dates = [d.strip() for d in args.train_dates.split(",") if d.strip()]
        eval_dates = [d.strip() for d in args.eval_dates.split(",") if d.strip()]
    else:
        raise ValueError("Provide either (--train-dates and --eval-dates) or (--train-days and --eval-days)")

    # Build Release engine once for fast multi-day evaluation
    run_cmd(["dotnet", "build", str(repo_root / "services" / "engine" / "src" / "QuantEngine.csproj"), "-c", "Release"], cwd=repo_root)
    engine_dll = repo_root / "services" / "engine" / "src" / "bin" / "Release" / "net10.0" / "QuantEngine.dll"

    ensure_data_and_features(
        repo_root=repo_root,
        python_bin=sys.executable,
        engine_dll=engine_dll,
        symbol=args.symbol,
        dates=sorted(set(train_dates + eval_dates)),
        config_dir=config_dir,
        data_dir=data_dir,
        max_rows_per_day=args.max_rows_per_day,
    )

    models_dir = data_dir / "models"
    champ_onnx = models_dir / f"{args.symbol}.onnx"
    champ_meta = models_dir / f"{args.symbol}.meta.json"
    chall_prefix = f"{args.symbol}_challenger"
    chall_onnx = models_dir / f"{chall_prefix}.onnx"
    chall_meta = models_dir / f"{chall_prefix}.meta.json"

    print(f"\n=== Training Challenger on {train_dates} ===")
    train_and_export(
        symbol=args.symbol,
        dates=train_dates,
        config_dir=config_dir,
        data_dir=data_dir,
        k1_tp=args.k1_tp,
        k2_sl=args.k2_sl,
        max_hold_s=args.max_hold_s,
        out_prefix=chall_prefix,
    )

    print(f"\n=== Evaluating Challenger OUT-OF-SAMPLE on {eval_dates} ===")
    chall_res = evaluate_model_oos(
        repo_root, engine_dll, args.symbol, chall_prefix, eval_dates, "cc_challenger", config_dir, data_dir, args.n_trials
    )

    champ_res = None
    if champ_onnx.exists() and champ_meta.exists():
        print(f"\n=== Evaluating Current Champion OUT-OF-SAMPLE on {eval_dates} ===")
        champ_res = evaluate_model_oos(
            repo_root, engine_dll, args.symbol, args.symbol, eval_dates, "cc_champion", config_dir, data_dir, args.n_trials
        )

    # Promotion decision
    promoted = False
    reason = ""
    if chall_res["max_drawdown_bps_mtm"] > 300:
        reason = f"REJECTED: Challenger MaxDD {chall_res['max_drawdown_bps_mtm']} bps > 300 bps limit."
    elif champ_res is None:
        promoted = True
        reason = "PROMOTED: No previous Champion existed; Challenger initialized as Champion."
    elif chall_res["net_pnl"] > champ_res["net_pnl"] and chall_res["max_drawdown_bps_mtm"] <= champ_res["max_drawdown_bps_mtm"] + 50:
        promoted = True
        reason = (
            f"PROMOTED: Challenger OOS Net PnL ({chall_res['net_pnl']}) beat Champion ({champ_res['net_pnl']}) "
            f"within drawdown tolerance."
        )
    else:
        reason = (
            f"KEPT CHAMPION: Challenger OOS Net PnL ({chall_res['net_pnl']}, Maker {chall_res['maker_pct']}%) "
            f"did not beat Champion ({champ_res['net_pnl']}, Maker {champ_res['maker_pct']}%)."
        )

    if promoted:
        shutil.copy2(chall_onnx, champ_onnx)
        shutil.copy2(chall_meta, champ_meta)

    audit_entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": args.symbol,
        "train_dates": train_dates,
        "eval_dates": eval_dates,
        "promoted": promoted,
        "decision_reason": reason,
        "champion_oos": champ_res,
        "challenger_oos": chall_res,
    }

    history_file = models_dir / "champion_challenger_history.jsonl"
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(audit_entry) + "\n")

    print("\n================ CHAMPION vs CHALLENGER SUMMARY ================")
    print(json.dumps(audit_entry, indent=2))


if __name__ == "__main__":
    main()
