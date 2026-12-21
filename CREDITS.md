# Credits & Upstream Sources

**rf-lstm-traffic** does **not** vendor third-party agent skill files directly in GitHub. Upstream skills are declared in [`skills-lock.json`](skills-lock.json):

```bash
npx skills install
npx skills update
```

- **Humanizer (`blader/humanizer`)** — Siqi Chen (`@blader`), [github.com/blader/humanizer](https://github.com/blader/humanizer) (MIT) & [Wikipedia `WP:AISIGNS`](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing) (CC BY-SA 4.0).
- **Python OSS:** pandas (BSD-3-Clause), NumPy (BSD-3-Clause), scikit-learn (BSD-3-Clause), Matplotlib (PSF-based), optional TensorFlow (Apache-2.0), Ruff (MIT), pytest (MIT).
