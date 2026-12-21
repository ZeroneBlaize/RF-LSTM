from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rf_lstm_traffic import (
    build_sequences,
    evaluate_baselines,
    load_dataset,
    prepare_supervised_frame,
    run_pipeline,
    save_benchmark_plot,
)


def test_build_sequences_independent_of_target_in_features() -> None:
    features = np.arange(20, dtype=np.float32).reshape(10, 2)
    targets = np.arange(100, 110, dtype=np.float32)
    x_seq, y_seq = build_sequences(features, targets, time_steps=3)
    assert x_seq.shape == (7, 3, 2)
    assert y_seq.shape == (7,)
    assert y_seq[0] == 103.0
    assert y_seq[-1] == 109.0


def test_run_pipeline_with_baselines_and_plot(tmp_path: Path) -> None:
    df = load_dataset()
    result = run_pipeline(df, top_k=3, time_steps=3, backend="rf")
    assert result["backend"] == "rf"
    assert len(result["top_features"]) == 3
    assert set(result["baselines"].keys()) == {"persistence", "moving_average"}
    out = tmp_path / "bench.png"
    save_benchmark_plot(result, out)
    assert out.is_file() and out.stat().st_size > 1000


def test_evaluate_baselines_shapes() -> None:
    arr = np.linspace(100, 200, 12)
    out = evaluate_baselines(arr, raw_split=8, time_steps=3)
    assert len(out["persistence"]["preds"]) == 4
    assert len(out["moving_average"]["preds"]) == 4


def test_prepare_supervised_frame_validation() -> None:
    bad = pd.DataFrame({"Time": ["a", "b"], "Vehicle Count": [1, 2]})
    with pytest.raises(ValueError, match="at least 6"):
        prepare_supervised_frame(bad)
