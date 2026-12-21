# Agent Guidelines: rf-lstm-traffic

- **Verify before pushing:** `ruff check src tests`, `pytest -v`, and `python -m rf_lstm_traffic.cli --backend rf --json` (or `rf-lstm-traffic`).
- **Upstream skills:** External skills are declared in [`skills-lock.json`](skills-lock.json) — never vendor third-party `SKILL.md` files into git.
- **Honesty & Hygiene:** Keep train/validation splits leak-free; contact email is `zeroneblaize+github@gmail.com` only.
