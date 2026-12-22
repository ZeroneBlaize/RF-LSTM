"""Leak-free traffic forecasting pipeline with baseline comparisons."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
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


def load_dataset(csv_path: Path | None = None, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Load traffic dataset from CSV or return built-in sample DataFrame."""
    if csv_path is None:
        return pd.DataFrame(SAMPLE_DATA)
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"CSV must contain target column '{target_col}'.")
    return df


def prepare_supervised_frame(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Build next-step supervised DataFrame using numeric columns only."""
    if target_col not in df.columns:
        raise ValueError(f"Dataset missing target column '{target_col}'.")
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
    x_train: pd.DataFrame,
    y_train: pd.Series,
    top_k: int = 4,
    random_state: int = 42,
) -> tuple[list[str], pd.Series]:
    """Fit RandomForest strictly on training rows to rank feature importances."""
    rf = RandomForestRegressor(n_estimators=100, random_state=random_state)
    rf.fit(x_train, y_train)
    importances = pd.Series(
        rf.feature_importances_, index=x_train.columns
    ).sort_values(ascending=False)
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, safe MAPE (%), and R^2 on validation predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    nonzero = np.abs(y_true) > 1e-8
    if np.any(nonzero):
        rel_err = np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])
        mape = float(np.mean(rel_err) * 100.0)
    else:
        mape = 0.0
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def evaluate_baselines(
    targets: np.ndarray,
    raw_split: int,
    time_steps: int,
) -> dict[str, dict[str, Any]]:
    """Compute leak-free Persistence and Moving Average baselines on validation slice."""
    seq_split = max(1, raw_split - time_steps)
    val_start = seq_split + time_steps
    y_val = targets[val_start:]

    persistence = targets[val_start - 1 : len(targets) - 1]
    moving_avg = np.array([
        np.mean(targets[i - time_steps : i]) for i in range(val_start, len(targets))
    ], dtype=np.float64)

    return {
        "persistence": {
            **compute_metrics(y_val, persistence),
            "preds": [round(float(v), 2) for v in persistence],
        },
        "moving_average": {
            **compute_metrics(y_val, moving_avg),
            "preds": [round(float(v), 2) for v in moving_avg],
        },
    }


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
    """Execute leak-free split -> RF selection -> scaling -> model + baselines."""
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

    x_seq, y_seq = build_sequences(x_all_scaled, y_all_scaled, time_steps=time_steps)
    seq_split = max(1, raw_split - time_steps)
    seq_split = min(seq_split, len(x_seq) - 1)

    x_train, x_val = x_seq[:seq_split], x_seq[seq_split:]
    y_train, y_val = y_seq[:seq_split], y_seq[seq_split:]

    tf_available = importlib.util.find_spec("tensorflow") is not None
    chosen = backend
    if chosen == "auto":
        chosen = "lstm" if tf_available else "rf"
    if chosen == "lstm" and not tf_available:
        raise RuntimeError(
            "TensorFlow is not installed. Install rf-lstm-traffic[lstm] or pass --backend rf."
        )

    history_losses: dict[str, list[float]] = {}
    if chosen == "lstm":
        import tensorflow as tf
        from tensorflow.keras import Input, Sequential
        from tensorflow.keras.layers import LSTM, Dense

        tf.keras.utils.set_random_seed(random_state)
        model = Sequential([
            Input(shape=(x_train.shape[1], x_train.shape[2])),
            LSTM(50),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        hist = model.fit(
            x_train,
            y_train,
            epochs=epochs,
            batch_size=min(4, len(x_train)),
            validation_data=(x_val, y_val),
            verbose=0,
        )
        preds_scaled = model.predict(x_val, verbose=0).ravel()
        history_losses = {
            "loss": [float(v) for v in hist.history.get("loss", [])],
            "val_loss": [float(v) for v in hist.history.get("val_loss", [])],
        }
    else:
        rf_forecaster = RandomForestRegressor(n_estimators=150, random_state=random_state)
        rf_forecaster.fit(x_train.reshape(len(x_train), -1), y_train)
        preds_scaled = rf_forecaster.predict(x_val.reshape(len(x_val), -1))

    y_val_inv = y_scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()
    preds_inv = y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    raw_targets = sup["Target"].to_numpy(dtype=np.float64)
    baselines = evaluate_baselines(raw_targets, raw_split=raw_split, time_steps=time_steps)

    model_metrics = compute_metrics(y_val_inv, preds_inv)

    return {
        "backend": chosen,
        "target_col": target_col,
        "train_ratio": train_ratio,
        "time_steps": time_steps,
        "random_state": random_state,
        "rows_total": int(len(sup)),
        "train_sequences": int(len(x_train)),
        "val_sequences": int(len(x_val)),
        "top_features": top_features,
        "feature_importances": {k: round(float(v), 4) for k, v in importances.items()},
        "val_mae": model_metrics["mae"],
        "val_rmse": model_metrics["rmse"],
        "val_mape_pct": model_metrics["mape_pct"],
        "val_r2": model_metrics["r2"],
        "baselines": baselines,
        "y_val_actual": [round(float(v), 2) for v in y_val_inv],
        "y_val_pred": [round(float(v), 2) for v in preds_inv],
        "history": history_losses,
    }


def save_predictions_csv(result: dict[str, Any], csv_out: Path) -> None:
    """Export validation actuals, predictions, baselines, and residuals to CSV."""
    actual = result["y_val_actual"]
    pred = result["y_val_pred"]
    pers = result["baselines"]["persistence"]["preds"]
    mavg = result["baselines"]["moving_average"]["preds"]
    rows = [
        {
            "step": i + 1,
            "actual": actual[i],
            "predicted": pred[i],
            "residual": round(float(actual[i] - pred[i]), 3),
            "persistence": pers[i],
            "moving_average": mavg[i],
        }
        for i in range(len(actual))
    ]
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_out, index=False)


def save_benchmark_plot(result: dict[str, Any], plot_out: Path) -> None:
    """Save side-by-side importance & forecast PNG (colorblind-safe Okabe-Ito)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("#fafafa")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#d4d4d8")
        ax.spines["bottom"].set_color("#d4d4d8")

    # Left: single-series bar chart — neutral charcoal ink (no unnecessary color)
    imp = result["feature_importances"]
    names = list(imp.keys())[::-1]
    vals = [imp[k] for k in names]
    axes[0].barh(names, vals, color="#27272a", height=0.62)
    axes[0].set_title("RF Feature Importances (Train Split)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Relative Importance (sum = 1.0)")
    axes[0].set_xlim(0, max(vals) * 1.15 if vals else 1.0)
    axes[0].grid(axis="x", color="#e4e4e7", linewidth=0.8)
    axes[0].set_axisbelow(True)

    # Right: multi-series forecast — Okabe-Ito hues + redundant marker/dash encodings
    steps = list(range(1, len(result["y_val_actual"]) + 1))
    axes[1].plot(
        steps,
        result["y_val_actual"],
        marker="o",
        linewidth=2.0,
        color="#18181b",
        label="Actual",
    )
    rf_label = (
        f"{result['backend'].upper()} (RMSE {result['val_rmse']}, "
        f"R² {result.get('val_r2', 'n/a')})"
    )
    axes[1].plot(
        steps,
        result["y_val_pred"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#d55e00",
        label=rf_label,
    )
    ma = result["baselines"]["moving_average"]
    axes[1].plot(
        steps,
        ma["preds"],
        marker="^",
        linestyle=":",
        linewidth=1.8,
        color="#0072b2",
        label=f"Moving Avg (RMSE {ma['rmse']})",
    )
    axes[1].set_title(f"Validation Forecast (n={len(steps)} steps)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Validation Step")
    axes[1].set_ylabel(str(result.get("target_col", TARGET_COLUMN)))
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].legend(fontsize=8, frameon=True, edgecolor="#e4e4e7")
    axes[1].grid(color="#e4e4e7", linewidth=0.8)
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_out, dpi=160)
    plt.close(fig)
