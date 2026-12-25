"""Purged Walk-Forward LightGBM trainer exporting ONNX (no zipmap) + meta.json:
  - --mode bars (Rota A): Binary Meta-Labeling over DollarBars + tick-level disambiguation
  - --mode l2 (legacy): 3-class/binary L2 features
"""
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from labeling import apply_dollar_bar_meta_labeling, apply_triple_barrier, load_instrument_cfg

BAR_FEATURES = [
    "vol_compression",
    "cvd_bar_norm",
    "cvd_zscore_20",
    "absorption_score",
    "funding_rate_bps",
    "funding_zscore_30",
    "ret_1",
    "ret_4",
    "ret_12",
    "bar_duration_log",
    "hour_sin",
    "hour_cos",
    "primary_signal",
]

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
    min_embargo: int = 4,
    embargo_pct: float = 0.02,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n = len(ts)
    if n < 30:
        cut = max(1, int(n * 0.7))
        return [(np.arange(0, cut), np.arange(cut, n))]

    fold_size = n // (n_splits + 1)
    embargo = max(min_embargo, int(n * embargo_pct))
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
        if len(train_idx) >= 15 and len(test_idx) >= 5:
            splits.append((train_idx, test_idx))

    return splits


def train_bars_meta_model(
    symbol: str,
    dates: list[str],
    config_dir: Path,
    data_dir: Path,
    k1_tp: float = 2.0,
    k2_sl: float = 1.0,
    vertical_bars: int = 4,
    out_prefix: str | None = None,
) -> dict:
    """
    Rota A Binary Meta-Labeling trainer over DollarBars:
      - Loads bars.parquet + real raw/trades for tick-level intra-bar disambiguation
      - Filters to Primary Causal Model candidates (primary_signal != 0)
      - Trains strongly regularized binary LightGBM (1 = net-of-cost TP, 0 = SL/timeout)
      - Exports ONNX (zipmap=False) + meta.json with classes=[0, 1]
    """
    inst_cfg = load_instrument_cfg(config_dir, symbol)
    labeled_parts: list[pl.DataFrame] = []

    for d in sorted(dates):
        bars_path = data_dir / "bars" / f"symbol={symbol}" / f"date={d}" / "bars.parquet"
        trades_path = data_dir / "raw" / "trades" / f"symbol={symbol}" / f"date={d}" / "part-000.parquet"
        if not bars_path.exists():
            raise FileNotFoundError(f"DollarBars file not found: {bars_path}")
        if not trades_path.exists():
            raise FileNotFoundError(f"Raw trades file not found: {trades_path}")

        b_df = pl.read_parquet(bars_path)
        t_df = pl.read_parquet(trades_path, columns=["ts_exchange_ns", "price_raw"])
        tr_ts = t_df["ts_exchange_ns"].to_numpy()
        tr_px = t_df["price_raw"].to_numpy()

        lbl_df = apply_dollar_bar_meta_labeling(
            b_df, tr_ts, tr_px, inst_cfg, k1_tp=k1_tp, k2_sl=k2_sl, vertical_bars=vertical_bars
        )
        labeled_parts.append(lbl_df)

    full_df = pl.concat(labeled_parts, how="vertical").sort("ts_close_ns")
    raw_cand_count = full_df.filter(pl.col("primary_signal") != 0).height
    cand_df = full_df.filter((pl.col("primary_signal") != 0) & (pl.col("entry_filled") == True))
    print(f"[trainer:bars] Primary candidates={raw_cand_count} -> actually filled={cand_df.height} ({100.0 * cand_df.height / max(1, raw_cand_count):.1f}% fill rate)")

    if cand_df.height < 10:
        raise ValueError(f"Too few Primary Model candidate signals ({cand_df.height}) across {len(dates)} days.")

    X = (
        cand_df.select([pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in BAR_FEATURES])
        .to_numpy()
        .astype(np.float32)
    )
    y = cand_df["meta_label"].to_numpy().astype(np.int32)
    ts = cand_df["ts_close_ns"].to_numpy()
    t_barrier = cand_df["t_barrier_ns"].to_numpy()

    pos_count = int(np.sum(y == 1))
    neg_count = int(np.sum(y == 0))
    print(
        f"[trainer:bars] {full_df.height} total DollarBars -> {cand_df.height} primary candidates "
        f"(meta_label: 1={pos_count}, 0={neg_count}, base_rate={100.0 * pos_count / len(y):.1f}%)"
    )

    if pos_count == 0 or neg_count == 0:
        raise ValueError(f"Meta-labeling produced only one class (1={pos_count}, 0={neg_count}).")

    splits = purged_walk_forward_splits(ts, t_barrier, n_splits=3, min_embargo=vertical_bars + 2)
    val_accs: list[float] = []
    val_f1s: list[float] = []
    val_aucs: list[float] = []

    lgb_params = dict(
        objective="binary",
        n_estimators=100,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=8,
        min_child_samples=20,
        reg_alpha=1.5,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[te_idx])[:, 1]
        preds = (probs >= 0.5).astype(np.int32)
        acc = float(accuracy_score(y[te_idx], preds))
        f1 = float(f1_score(y[te_idx], preds, zero_division=0))
        auc = float(roc_auc_score(y[te_idx], probs)) if len(np.unique(y[te_idx])) == 2 else 0.5
        val_accs.append(acc)
        val_f1s.append(f1)
        val_aucs.append(auc)
        print(f"[trainer:bars] Fold {fold_i + 1}: train={len(tr_idx)}, test={len(te_idx)}, acc={acc:.4f}, f1={f1:.4f}, auc={auc:.4f}")

    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X, y)

    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = out_prefix or f"{symbol}_bars"
    onnx_path = models_dir / f"{stem}.onnx"
    meta_path = models_dir / f"{stem}.meta.json"

    initial_types = [("float_input", FloatTensorType([None, len(BAR_FEATURES)]))]
    onnx_model = onnxmltools.convert_lightgbm(
        final_clf,
        initial_types=initial_types,
        target_opset=15,
        zipmap=False,
    )
    onnxmltools.utils.save_model(onnx_model, str(onnx_path))

    schema_hash = hashlib.sha256(",".join(BAR_FEATURES).encode("utf-8")).hexdigest()[:16]
    meta = {
        "symbol": symbol,
        "mode": "dollar_bars_meta_labeling",
        "train_dates": sorted(dates),
        "book_capability": "TRADES_ONLY",
        "features": BAR_FEATURES,
        "schema_hash": schema_hash,
        "k1_tp": k1_tp,
        "k2_sl": k2_sl,
        "max_hold_s": vertical_bars * 1800,
        "vertical_bars": vertical_bars,
        "classes": [0, 1],
        "class_counts": {"0": neg_count, "1": pos_count},
        "walk_forward_mean_acc": float(np.mean(val_accs)) if val_accs else 0.0,
        "walk_forward_mean_f1": float(np.mean(val_f1s)) if val_f1s else 0.0,
        "walk_forward_mean_auc": float(np.mean(val_aucs)) if val_aucs else 0.5,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[trainer:bars] Exported Meta-Model ONNX -> {onnx_path}")
    print(f"[trainer:bars] Exported metadata        -> {meta_path}")
    return meta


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
        part = pl.read_parquet(feat_path)
        part = add_derived_features(part)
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
        raise ValueError(f"Need at least 2 classes, got {counts}")

    class_to_idx = {c: i for i, c in enumerate(present_classes)}
    y = np.array([class_to_idx[v] for v in y_raw], dtype=np.int32)
    is_binary = len(present_classes) == 2

    splits = purged_walk_forward_splits(ts, t_barrier, n_splits=3)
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

    val_accs, val_f1s = [], []
    for tr_idx, te_idx in splits:
        if len(np.unique(y[tr_idx])) < 2:
            continue
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict(X[te_idx])
        val_accs.append(float(accuracy_score(y[te_idx], preds)))
        val_f1s.append(float(f1_score(y[te_idx], preds, average="macro", zero_division=0)))

    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X, y)

    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = out_prefix or symbol
    onnx_path = models_dir / f"{stem}.onnx"
    meta_path = models_dir / f"{stem}.meta.json"

    onnx_model = onnxmltools.convert_lightgbm(
        final_clf,
        initial_types=[("float_input", FloatTensorType([None, len(feature_cols)]))],
        target_opset=15,
        zipmap=False,
    )
    onnxmltools.utils.save_model(onnx_model, str(onnx_path))

    meta = {
        "symbol": symbol,
        "train_dates": sorted(dates),
        "book_capability": book_cap,
        "features": feature_cols,
        "schema_hash": hashlib.sha256(",".join(feature_cols).encode("utf-8")).hexdigest()[:16],
        "k1_tp": k1_tp,
        "k2_sl": k2_sl,
        "max_hold_s": max_hold_s,
        "classes": present_classes,
        "class_counts": counts,
        "walk_forward_mean_acc": float(np.mean(val_accs)) if val_accs else 0.0,
        "walk_forward_mean_macro_f1": float(np.mean(val_f1s)) if val_f1s else 0.0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Purged Walk-Forward LightGBM trainer -> ONNX")
    parser.add_argument("--mode", choices=["bars", "l2"], default="bars")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--date", default=None)
    parser.add_argument("--dates", default=None)
    parser.add_argument("--config-dir", default="/app/config")
    parser.add_argument("--data-dir", default="/app/data")
    parser.add_argument("--k1-tp", type=float, default=2.0)
    parser.add_argument("--k2-sl", type=float, default=1.0)
    parser.add_argument("--max-hold-s", type=int, default=300)
    parser.add_argument("--vertical-bars", type=int, default=4)
    parser.add_argument("--out-prefix", default=None)
    args = parser.parse_args()

    date_list = [d.strip() for d in args.dates.split(",") if d.strip()] if args.dates else ([args.date.strip()] if args.date else [])
    if not date_list:
        raise ValueError("Provide --date or --dates")

    if args.mode == "bars":
        train_bars_meta_model(
            symbol=args.symbol,
            dates=date_list,
            config_dir=Path(args.config_dir),
            data_dir=Path(args.data_dir),
            k1_tp=args.k1_tp,
            k2_sl=args.k2_sl,
            vertical_bars=args.vertical_bars,
            out_prefix=args.out_prefix,
        )
    else:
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
