# rf-lstm-traffic

Leak-free hybrid **Random Forest** feature selection + **LSTM / Random Forest** traffic forecasting packaged as a typed Python library (`pyproject.toml`, `src/rf_lstm_traffic/`).

![rf-lstm-traffic benchmark comparison](docs/figures/benchmark.png)

## Key Features
- **Zero data leakage:** Splits chronologically *before* fitting `RandomForestRegressor` importances and `MinMaxScaler`.
- **Safe target extraction:** Sequence targets are sliced directly from the target series rather than assuming the target lands in `top_k`.
- **Baselines included:** Evaluates **Persistence** (`MAE 87.5`, `RMSE 90.139`) and **Moving Average** (`MAE 112.5`, `RMSE 126.106`) alongside the model (`RF`: `MAE 20.083`, `RMSE 29.52` on the built-in sample).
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
