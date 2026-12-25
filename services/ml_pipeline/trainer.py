"""Purged Walk-Forward LightGBM trainer (single or multi-day) exporting ONNX + meta.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import polars as pl
from sklearn.metrics import accuracy_score, f1_score

from labeling import apply_triple_barrier, load_instrument_cfg

L2_FEATURES = [
    "spread_bps",
    "obi_l1",
    "obi_l5",
    "obi_l10",
    "ofi_l1",
    "trade_imb_5s",
    "trade_imb_15s",
    "trade_imb_60s",
    "cvd_300s",
    "realized_vol_30s",
    "vol_compression",
    "funding_rate_bps",
    "oi_delta_pct",
    "micro_minus_mid_bps",
]

L1_FEATURES = [
    "spread_bps",
    "obi_l1",
    "ofi_l1",
    "realized_vol_30s",
    "micro_minus_mid_bps",
]


def add_derived_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        (
            (pl.col("micro_price_f64") - pl.col("mid_price_f64"))
            / pl.col("mid_price_f64")
            * 10_000.0
        )
        .fill_nan(0.0)
        .fill_null(0.0)
        .cast(pl.Float32)
        .alias("micro_minus_mid_bps")
    )


def purged_walk_forward_splits(
    ts: np.ndarray,
    t_barrier: np.ndarray,
    n_splits: int = 3,
    embargo_pct: float = 0.02,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Expanding-window Purged Walk-Forward splits with embargo.
    Removes training samples whose triple-barrier window overlaps the test start.
    """
    n = len(ts)
    if n < 40:
        cut = max(1, int(n * 0.7))
        return [(np.arange(0, cut), np.arange(cut, n))]

    fold_size = n // (n_splits + 1)
    embargo = max(1, int(n * embargo_pct))
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    for k in range(1, n_splits + 1):
        test_start = k * fold_size
        test_end = min(n, (k + 1) * fold_size)
        if test_end <= test_start:
            continue

        test_start_ts = ts[test_start]
        train_candidates = np.arange(0, max(0, test_start - embargo))
        valid_mask = t_barrier[train_candidates] < test_start_ts
        train_idx = train_candidates[valid_mask]
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) >= 20 and len(test_idx) >= 5:
            splits.append((train_idx, test_idx))

    return splits


def train_and_export(
    symbol: str,
    dates: list[str],
    config_dir: Path,
    data_dir: Path,
    k1_tp: float = 2.0,
    k2_sl: float = 1.0,
    max_hold_s: int = 300,
    out_prefix: str | None = None,
) -> dict:
    inst_cfg = load_instrument_cfg(config_dir, symbol)
    book_cap = inst_cfg["book_capability"].upper()
    feature_cols = L1_FEATURES if book_cap == "L1_ONLY" else L2_FEATURES

    dfs: list[pl.DataFrame] = []
    for d in sorted(dates):
        feat_path = data_dir / "features" / f"symbol={symbol}" / f"date={d}" / "features.parquet"
        if not feat_path.exists():
            raise FileNotFoundError(f"Features file not found: {feat_path}")
        part = pl.read_parquet(feat_path)
        part = add_derived_features(part)
        # Apply Triple Barrier per day so barriers never bleed across missing overnight gaps
        part = apply_triple_barrier(part, inst_cfg, k1_tp=k1_tp, k2_sl=k2_sl, max_hold_s=max_hold_s)
        dfs.append(part)

    df = pl.concat(dfs, how="vertical").sort("ts_visible_ns")

    X = (
        df.select([pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in feature_cols])
        .to_numpy()
        .astype(np.float32)
    )
    y_raw = df["label"].to_numpy().astype(np.int32)
    ts = df["ts_visible_ns"].to_numpy()
    t_barrier = df["t_barrier_ns"].to_numpy()

    all_classes = [-1, 0, 1]
    counts = {c: int(np.sum(y_raw == c)) for c in all_classes}
    present_classes = [c for c in all_classes if counts[c] > 0]
    if len(present_classes) < 2:
        raise ValueError(f"Need at least 2 classes to train LightGBM, got class counts={counts}")

    class_to_idx = {c: i for i, c in enumerate(present_classes)}
    y = np.array([class_to_idx[v] for v in y_raw], dtype=np.int32)
    is_binary = len(present_classes) == 2

    print(f"[trainer] Loaded {len(y)} rows across {len(dates)} day(s) ({', '.join(dates)}). Class counts={counts} (mode={'binary' if is_binary else 'multiclass'})")

    splits = purged_walk_forward_splits(ts, t_barrier, n_splits=3, embargo_pct=0.02)
    val_accs: list[float] = []
    val_f1s: list[float] = []

    # Strongly regularized LightGBM to prevent overfitting microstructure noise
    lgb_params: dict = dict(
        objective="binary" if is_binary else "multiclass",
        n_estimators=100,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=12,
        min_child_samples=30,
        reg_alpha=1.0,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    if not is_binary:
        lgb_params["num_class"] = len(present_classes)

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict(X[te_idx])
        acc = float(accuracy_score(y[te_idx], preds))
        f1 = float(f1_score(y[te_idx], preds, average="macro", zero_division=0))
        val_accs.append(acc)
        val_f1s.append(f1)
        print(f"[trainer] Fold {fold_i + 1}: train={len(tr_idx)}, test={len(te_idx)}, acc={acc:.4f}, macro_f1={f1:.4f}")

    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X, y)

    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = out_prefix or symbol
    onnx_path = models_dir / f"{stem}.onnx"
    meta_path = models_dir / f"{stem}.meta.json"

    initial_types = [("float_input", FloatTensorType([None, len(feature_cols)]))]
    onnx_model = onnxmltools.convert_lightgbm(
        final_clf,
        initial_types=initial_types,
        target_opset=15,
        zipmap=False,
    )
    onnxmltools.utils.save_model(onnx_model, str(onnx_path))

    schema_hash = hashlib.sha256(",".join(feature_cols).encode("utf-8")).hexdigest()[:16]
    meta = {
        "symbol": symbol,
        "train_dates": sorted(dates),
        "book_capability": book_cap,
        "features": feature_cols,
        "schema_hash": schema_hash,
        "k1_tp": k1_tp,
        "k2_sl": k2_sl,
        "max_hold_s": max_hold_s,
        "classes": present_classes,
        "class_counts": counts,
        "walk_forward_mean_acc": float(np.mean(val_accs)) if val_accs else 0.0,
        "walk_forward_mean_macro_f1": float(np.mean(val_f1s)) if val_f1s else 0.0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[trainer] Exported ONNX model -> {onnx_path}")
    print(f"[trainer] Exported metadata   -> {meta_path}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-day Purged Walk-Forward LightGBM trainer -> ONNX")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--date", default=None, help="Single date YYYY-MM-DD")
    parser.add_argument("--dates", default=None, help="Comma-separated list of dates YYYY-MM-DD,YYYY-MM-DD")
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    parser.add_argument("--k1-tp", type=float, default=2.0)
    parser.add_argument("--k2-sl", type=float, default=1.0)
    parser.add_argument("--max-hold-s", type=int, default=300)
    parser.add_argument("--out-prefix", default=None, help="Optional model filename prefix (e.g. BTCUSDT_PERP_challenger)")
    args = parser.parse_args()

    if args.dates:
        date_list = [d.strip() for d in args.dates.split(",") if d.strip()]
    elif args.date:
        date_list = [args.date.strip()]
    else:
        raise ValueError("Provide --date or --dates")

    train_and_export(
        symbol=args.symbol,
        dates=date_list,
        config_dir=Path(args.config_dir),
        data_dir=Path(args.data_dir),
        k1_tp=args.k1_tp,
        k2_sl=args.k2_sl,
        max_hold_s=args.max_hold_s,
        out_prefix=args.out_prefix,
    )


if __name__ == "__main__":
    main()
