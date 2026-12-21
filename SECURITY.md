# Security Policy

- **Zero secrets / API keys / telemetry:** Runs 100% locally on user-supplied CSVs or the built-in synthetic traffic sample.
- **Input validation:** Validates required columns, numeric coercion, minimum sequence lengths, and `train_ratio` bounds.
- **CI hygiene:** Runs `ruff`, `mypy`, `pytest`, and a secret/email leak grep guard.

Contact: [zeroneblaize+github@gmail.com](mailto:zeroneblaize+github@gmail.com).
