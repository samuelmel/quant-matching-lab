"""Single Clean 90-Day A/B Test of the Pure Primary Causal Rule (--bypass-meta, NO ONNX):
  Arm A: maker_trade_through (Limit Maker entry w/ 120s TTL + Maker TP + Taker SL)
  Arm B: taker_market        (Immediate Taker entry + 2bps slip + Maker TP + Taker SL)

Uses 100% real OKX trades (zero truncation, zero synthetic L1), increments trials_counter.json
honestly for each arm, and reports full concatenated OOS metrics + DSR.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date as date_cls, timedelta
from pathlib import Path

from report import generate_concatenated_oos_report, get_and_increment_trials_counter


def run_cmd(cmd: list[str], cwd: Path) -> str:
    print(f"[cmd] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, check=True, text=True, capture_output=True)
    for line in proc.stdout.splitlines():
        if "TOTAL:" in line or "[okx_history]" in line or "[okx_funding]" in line:
            print(line)
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description="90-Day Pure Primary Rule A/B Test (Maker Trade-Through vs Taker Market)")
    parser.add_argument("--symbol", default="ETHUSDT_PERP")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--warmup-days", type=int, default=7)
    parser.add_argument("--end-date", default="2026-12-23")
    parser.add_argument("--only-arm", choices=["both", "maker", "taker"], default="both")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    config_dir = (repo_root / args.config_dir).resolve()
    data_dir = (repo_root / args.data_dir).resolve()
    models_dir = data_dir / "models"

    end_d = date_cls.fromisoformat(args.end_date)
    total_days = args.days + args.warmup_days
    all_dates = [(end_d - timedelta(days=offset)).isoformat() for offset in range(total_days - 1, -1, -1)]
    warmup_dates = all_dates[: args.warmup_days]
    eval_dates = all_dates[args.warmup_days :]

    engine_dll = repo_root / "services" / "engine" / "src" / "bin" / "Release" / "net10.0" / "QuantEngine.dll"
    if not engine_dll.exists() or args.only_arm == "both":
        subprocess.run(["dotnet", "build", str(repo_root / "services" / "engine" / "src" / "QuantEngine.csproj"), "-c", "Release"], cwd=repo_root, check=True)

    if not args.skip_download:
        subprocess.run(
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
            check=True,
        )

    arms = [("A_maker_trade_through", "maker_trade_through"), ("B_taker_market", "taker_market")]
    if args.only_arm == "maker":
        arms = [arms[0]]
    elif args.only_arm == "taker":
        arms = [arms[1]]

    results = {}
    for arm_name, exec_mode in arms:
        n_trials = get_and_increment_trials_counter(models_dir, increment=True)
        run_base = f"ab90_{exec_mode}_{n_trials}"
        print(f"\n=== Running {arm_name} ({len(eval_dates)} days: {eval_dates[0]}..{eval_dates[-1]}, N={n_trials}) ===")
        out = run_cmd(
            [
                "dotnet",
                str(engine_dll),
                "replay-bars",
                "--symbol",
                args.symbol,
                "--bypass-meta",
                "--entry-exec-mode",
                exec_mode,
                "--warmup-dates",
                ",".join(warmup_dates),
                "--dates",
                ",".join(eval_dates),
                "--run-id",
                run_base,
                "--config-dir",
                str(config_dir),
                "--data-dir",
                str(data_dir),
            ],
            cwd=repo_root,
        )
        total_line = next((l for l in out.splitlines() if "TOTAL:" in l), "")
        run_ids = [f"{run_base}_{d.replace('-', '')}" for d in eval_dates]
        rep = generate_concatenated_oos_report(
            run_ids=run_ids,
            symbol=args.symbol,
            config_dir=config_dir,
            data_dir=data_dir,
            n_trials=n_trials,
            increment_counter=False,
            print_json=False,
        )
        rep["engine_total_line"] = total_line
        results[arm_name] = rep

    summary_path = models_dir / f"ab_primary_{args.days}d_{args.symbol}.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ 90-DAY PRIMARY RULE A/B SUMMARY ================")
    for arm, r in results.items():
        r_compact = {k: v for k, v in r.items() if k != "run_ids"}
        print(f"\n--- {arm} ---")
        print(json.dumps(r_compact, indent=2))


if __name__ == "__main__":
    main()
