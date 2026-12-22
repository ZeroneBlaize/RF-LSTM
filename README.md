![rf-lstm-traffic social banner](docs/figures/social-preview.png)

# rf-lstm-traffic

Leak-free hybrid **Random Forest** feature selection + **LSTM / Random Forest** traffic forecasting packaged as a typed Python library (`pyproject.toml`, `src/rf_lstm_traffic/`).

![rf-lstm-traffic benchmark comparison](docs/figures/benchmark.png)

*Color encoding: neutral charcoal encodes the single-series feature-importance bars; Okabe-Ito hues plus distinct marker shapes/line styles distinguish Actual, RF, and Moving Average forecasts (`n=4` validation steps, built-in sample).*

Sample CLI outputs: [`docs/examples/sample_predictions.csv`](docs/examples/sample_predictions.csv) · [`docs/examples/sample_report.json`](docs/examples/sample_report.json)

## Key Features
- **Zero data leakage:** Splits chronologically *before* fitting `RandomForestRegressor` importances and `MinMaxScaler`.
- **Safe target extraction:** Sequence targets are sliced directly from the target series rather than assuming the target lands in `top_k`.
- **Baselines & full metrics included:** Evaluates **Persistence** and **Moving Average** alongside the model with **MAE, RMSE, safe MAPE (%), and R²**.
- **Reproducible CLI exports:** Supports `--csv`, `--target`, `--top-k`, `--time-steps`, `--train-ratio`, `--seed`, `--predictions-out preds.csv`, `--report-out report.json`, and `--plot-out benchmark.png`.
- **Optional LSTM backend:** Uses Keras 3 `Input(shape=...)` when TensorFlow is installed (`pip install -e ".[lstm]"`), falling back cleanly to `scikit-learn` Random Forest under `--backend auto`.

## Quickstart

```bash
pip install -e ".[dev]"
rf-lstm-traffic --backend auto --plot-out docs/figures/benchmark.png --json
```

## Verification

```bash
ruff check src tests
mypy src tests
pytest -v
```

## Docs & Contact
- [`SECURITY.md`](SECURITY.md) · [`CREDITS.md`](CREDITS.md) · [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md)
- Contact: [zeroneblaize+github@gmail.com](mailto:zeroneblaize+github@gmail.com)
- License: MIT — see [`LICENSE`](LICENSE).
