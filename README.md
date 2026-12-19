# RF-LSTM Traffic Forecasting

Leak-free hybrid **Random Forest** feature selection + **LSTM** time-series forecasting pipeline (`scikit-learn` fallback included when TensorFlow is not installed).

## What Was Fixed
- **Eliminated data leakage:** Chronological train/validation split runs *before* fitting `RandomForestRegressor` feature importances and `MinMaxScaler`.
- **Fixed target-index crash:** Sequence targets (`y_seq`) are sliced directly from the target series instead of assuming `'Vehicle Count'` is always inside `top_features`.
- **Added scaling & metrics:** Scales features/target strictly on the training split, inverse-transforms validation predictions back to vehicle counts, and reports `MAE` and `RMSE`.
- **Keras 3 compatibility:** Uses explicit `Input(shape=...)` before `LSTM(50)`.
- **Headless CLI & tests:** Supports `--csv`, `--backend auto|lstm|rf`, `--top-k`, `--time-steps`, `--epochs`, `--plot-out`, `--no-plot`, and `--json`.

## Quickstart

```bash
pip install -r requirements.txt
# Optional for LSTM backend:
pip install tensorflow

# Run end-to-end with auto backend (uses LSTM if TensorFlow is installed, else RF):
python RF_LSTM_hybrid.py --no-plot --json

# Save forecast plot headlessly:
python RF_LSTM_hybrid.py --backend rf --no-plot --plot-out forecast.png
```

## Tests

```bash
pytest -v
```

## License

MIT — see [`LICENSE`](LICENSE).
