"""Command-line interface for rf-lstm-traffic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rf_lstm_traffic.pipeline import (
    TARGET_COLUMN,
    load_dataset,
    run_pipeline,
    save_benchmark_plot,
    save_predictions_csv,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Leak-free RF + LSTM/RF Traffic Forecasting")
    ap.add_argument("--csv", type=Path, default=None, help="Optional CSV input")
    ap.add_argument(
        "--target", default=TARGET_COLUMN, help=f"Target column (default: {TARGET_COLUMN})"
    )
    ap.add_argument("--top-k", type=int, default=4, help="RF-selected top features")
    ap.add_argument("--time-steps", type=int, default=3, help="Sliding window length")
    ap.add_argument("--train-ratio", type=float, default=0.75, help="Train split in [0.5, 1.0)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--epochs", type=int, default=50, help="LSTM training epochs")
    ap.add_argument("--backend", choices=("auto", "lstm", "rf"), default="auto")
    ap.add_argument("--plot-out", type=Path, default=None, help="Save benchmark PNG plot")
    ap.add_argument("--predictions-out", type=Path, default=None, help="Save forecast CSV")
    ap.add_argument("--report-out", type=Path, default=None, help="Save JSON metrics report")
    ap.add_argument("--json", action="store_true", help="Emit JSON metrics")
    args = ap.parse_args()

    df = load_dataset(args.csv, target_col=args.target)
    result = run_pipeline(
        df,
        target_col=args.target,
        top_k=args.top_k,
        time_steps=args.time_steps,
        train_ratio=args.train_ratio,
        epochs=args.epochs,
        backend=args.backend,
        random_state=args.seed,
    )
    if args.plot_out is not None:
        save_benchmark_plot(result, args.plot_out)
    if args.predictions_out is not None:
        save_predictions_csv(result, args.predictions_out)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Backend: {result['backend']} | Top features: {', '.join(result['top_features'])}")
        print(
            f"Model     -> MAE: {result['val_mae']} | RMSE: {result['val_rmse']} | "
            f"MAPE: {result['val_mape_pct']}% | R2: {result['val_r2']}"
        )
        for bname, bmetrics in result["baselines"].items():
            print(
                f"{bname:<14} -> MAE: {bmetrics['mae']} | RMSE: {bmetrics['rmse']} | "
                f"MAPE: {bmetrics['mape_pct']}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
