#!/usr/bin/env python3
"""
Leak-free Hybrid Random Forest Feature Selection + LSTM Traffic Forecasting Pipeline.

Supports:
- Chronological train/validation split before feature selection & scaling (zero data leakage)
- Safe target extraction (never crashes if target column is outside top-k RF features)
- Optional TensorFlow/Keras LSTM backend with Keras 3 Input() layer, plus a clean
  scikit-learn RandomForest fallback (--backend rf or auto when TF is unavailable)
- CLI options for custom CSVs, headless plotting, and JSON metrics output
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import MinMaxScaler

TARGET_COLUMN = "Vehicle Count"

SAMPLE_DATA: dict[str, list[Any]] = {
    "Time": [
        "07:00 AM", "08:00 AM", "09:00 AM", "10:00 AM", "11:00 AM", "12:00 PM",
        "01:00 PM", "02:00 PM", "03:00 PM", "04:00 PM", "05:00 PM", "06:00 PM",
        "07:00 PM", "08:00 PM",
    ],
    "Vehicle Count": [300, 450, 600, 700, 800, 750, 650, 500, 550, 650, 700, 800, 700, 600],
    "Flow": [5.0, 7.5, 10.0, 11.7, 13.3, 12.5, 10.8, 8.3, 9.2, 10.8, 11.7, 13.3, 11.7, 10.0],
    "Signal Time": [35, 40, 45, 45, 50, 50, 45, 40, 40, 45, 50, 50, 45, 40],
    "Avg Speed": [35, 30, 25, 20, 20, 22, 25, 30, 28, 25, 20, 18, 22, 30],
    "Accident": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
}


def load_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    """Load traffic dataset from CSV or return built-in sample DataFrame."""
    if csv_path is None:
        return pd.DataFrame(SAMPLE_DATA)
    df = pd.read_csv(csv_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"CSV must contain target column '{TARGET_COLUMN}'.")
    return df


def prepare_supervised_frame(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Build next-step supervised dataframe using numeric columns only."""
    work = df.copy()
    work["Target"] = pd.to_numeric(work[target_col], errors="coerce").shift(-1)
    work = work.dropna(subset=["Target"])
    numeric_cols = [
        c for c in work.columns
        if c != "Target" and pd.api.types.is_numeric_dtype(work[c])
    ]
    if not numeric_cols:
        raise ValueError("No numeric feature columns found in dataset.")
    clean = work[numeric_cols + ["Target"]].dropna().reset_index(drop=True)
    if len(clean) < 6:
        raise ValueError(f"Need at least 6 clean rows after shifting; got {len(clean)}.")
    return clean


def select_top_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    top_k: int = 4,
    random_state: int = 42,
) -> tuple[list[str], pd.Series]:
    """Fit RandomForest strictly on training rows to rank feature importances."""
    rf = RandomForestRegressor(n_estimators=100, random_state=random_state)
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    k = max(1, min(top_k, len(importances)))
    return importances.index[:k].tolist(), importances


def build_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    time_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding windows (X_seq, y_seq) independent of whether target is in features."""
    if time_steps < 1:
        raise ValueError("time_steps must be >= 1.")
    if len(features) <= time_steps:
        raise ValueError(
            f"Not enough rows ({len(features)}) to build sequences with time_steps={time_steps}."
        )
    xs, ys = [], []
    for idx in range(len(features) - time_steps):
        xs.append(features[idx : idx + time_steps])
        ys.append(targets[idx + time_steps])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def run_pipeline(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    top_k: int = 4,
    time_steps: int = 3,
    train_ratio: float = 0.75,
    epochs: int = 50,
    backend: str = "auto",
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute leak-free split -> RF selection -> scaling -> LSTM or RF forecast."""
    if not (0.5 <= train_ratio < 1.0):
        raise ValueError("train_ratio must be in [0.5, 1.0).")

    sup = prepare_supervised_frame(df, target_col=target_col)
    raw_split = max(time_steps + 2, int(len(sup) * train_ratio))
    raw_split = min(raw_split, len(sup) - 1)

    feature_cols = [c for c in sup.columns if c != "Target"]
    train_df = sup.iloc[:raw_split]

    top_features, importances = select_top_features(
        train_df[feature_cols],
        train_df["Target"],
        top_k=top_k,
        random_state=random_state,
    )

    # Fit scalers strictly on the training split to prevent validation leakage.
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    x_train_scaled = x_scaler.fit_transform(train_df[top_features].to_numpy(dtype=np.float32))
    x_all_scaled = np.vstack([
        x_train_scaled,
        x_scaler.transform(sup.iloc[raw_split:][top_features].to_numpy(dtype=np.float32)),
    ])
    y_train_scaled = y_scaler.fit_transform(
        train_df["Target"].to_numpy(dtype=np.float32).reshape(-1, 1)
    ).ravel()
    y_all_scaled = np.concatenate([
        y_train_scaled,
        y_scaler.transform(
            sup.iloc[raw_split:]["Target"].to_numpy(dtype=np.float32).reshape(-1, 1)
        ).ravel(),
    ])

    X_seq, y_seq = build_sequences(x_all_scaled, y_all_scaled, time_steps=time_steps)
    seq_split = max(1, raw_split - time_steps)
    seq_split = min(seq_split, len(X_seq) - 1)

    X_train, X_val = X_seq[:seq_split], X_seq[seq_split:]
    y_train, y_val = y_seq[:seq_split], y_seq[seq_split:]

    tf_available = importlib.util.find_spec("tensorflow") is not None
    chosen = backend
    if chosen == "auto":
        chosen = "lstm" if tf_available else "rf"
    if chosen == "lstm" and not tf_available:
        raise RuntimeError(
            "TensorFlow is not installed. Install tensorflow or run with --backend rf / --backend auto."
        )

    history_losses: dict[str, list[float]] = {}
    if chosen == "lstm":
        import tensorflow as tf
        from tensorflow.keras import Input, Sequential
        from tensorflow.keras.layers import Dense, LSTM

        tf.keras.utils.set_random_seed(random_state)
        model = Sequential([
            Input(shape=(X_train.shape[1], X_train.shape[2])),
            LSTM(50),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        hist = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=min(4, len(X_train)),
            validation_data=(X_val, y_val),
            verbose=0,
        )
        preds_scaled = model.predict(X_val, verbose=0).ravel()
        history_losses = {
            "loss": [float(v) for v in hist.history.get("loss", [])],
            "val_loss": [float(v) for v in hist.history.get("val_loss", [])],
        }
    else:
        rf_forecaster = RandomForestRegressor(n_estimators=150, random_state=random_state)
        rf_forecaster.fit(X_train.reshape(len(X_train), -1), y_train)
        preds_scaled = rf_forecaster.predict(X_val.reshape(len(X_val), -1))

    y_val_inv = y_scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()
    preds_inv = y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()

    return {
        "backend": chosen,
        "rows_total": int(len(sup)),
        "train_sequences": int(len(X_train)),
        "val_sequences": int(len(X_val)),
        "top_features": top_features,
        "feature_importances": {k: round(float(v), 4) for k, v in importances.items()},
        "val_mae": round(float(mean_absolute_error(y_val_inv, preds_inv)), 3),
        "val_rmse": round(float(root_mean_squared_error(y_val_inv, preds_inv)), 3),
        "y_val_actual": [round(float(v), 2) for v in y_val_inv],
        "y_val_pred": [round(float(v), 2) for v in preds_inv],
        "history": history_losses,
    }


def save_plot(result: dict[str, Any], plot_out: Path | None, show_plot: bool) -> None:
    """Save training loss (LSTM) or actual vs predicted validation plot cleanly."""
    import matplotlib

    if not show_plot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    hist = result.get("history") or {}
    if hist.get("loss"):
        plt.plot(hist["loss"], label="Train Loss")
        if hist.get("val_loss"):
            plt.plot(hist["val_loss"], label="Val Loss")
        plt.title("LSTM Training & Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss (Scaled)")
    else:
        idx = range(1, len(result["y_val_actual"]) + 1)
        plt.plot(idx, result["y_val_actual"], marker="o", label="Actual")
        plt.plot(idx, result["y_val_pred"], marker="s", linestyle="--", label="Predicted")
        plt.title(f"Validation Forecast ({result['backend'].upper()})")
        plt.xlabel("Validation Step")
        plt.ylabel(TARGET_COLUMN)
    plt.legend()
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    if plot_out is not None:
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_out, dpi=150)
    if show_plot:
        plt.show()
    plt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Hybrid RF Feature Selection + LSTM Traffic Forecasting")
    ap.add_argument("--csv", type=Path, default=None, help="Optional CSV input with numeric features")
    ap.add_argument("--target", default=TARGET_COLUMN, help=f"Target column name (default: {TARGET_COLUMN})")
    ap.add_argument("--top-k", type=int, default=4, help="Number of RF-selected features (default: 4)")
    ap.add_argument("--time-steps", type=int, default=3, help="Sliding window length (default: 3)")
    ap.add_argument("--epochs", type=int, default=50, help="Training epochs for LSTM backend")
    ap.add_argument("--backend", choices=("auto", "lstm", "rf"), default="auto", help="Model backend")
    ap.add_argument("--plot-out", type=Path, default=None, help="Save plot image to path")
    ap.add_argument("--no-plot", action="store_true", help="Skip interactive plot display")
    ap.add_argument("--json", action="store_true", help="Output JSON summary")
    args = ap.parse_args()

    df = load_dataset(args.csv)
    result = run_pipeline(
        df,
        target_col=args.target,
        top_k=args.top_k,
        time_steps=args.time_steps,
        epochs=args.epochs,
        backend=args.backend,
    )
    if args.plot_out is not None or not args.no_plot:
        save_plot(result, plot_out=args.plot_out, show_plot=not args.no_plot)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Backend: {result['backend']} | Top features: {', '.join(result['top_features'])}")
        print(f"Validation sequences: {result['val_sequences']} | MAE: {result['val_mae']} | RMSE: {result['val_rmse']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
