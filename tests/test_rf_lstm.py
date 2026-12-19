import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RF_LSTM_hybrid import build_sequences, load_dataset, prepare_supervised_frame, run_pipeline


def test_build_sequences_independent_of_target_in_features():
    features = np.arange(20, dtype=np.float32).reshape(10, 2)
    targets = np.arange(100, 110, dtype=np.float32)
    X_seq, y_seq = build_sequences(features, targets, time_steps=3)
    assert X_seq.shape == (7, 3, 2)
    assert y_seq.shape == (7,)
    assert y_seq[0] == 103.0
    assert y_seq[-1] == 109.0


def test_run_pipeline_leak_free_rf_fallback(tmp_path: Path):
    df = load_dataset()
    result = run_pipeline(df, top_k=2, time_steps=3, backend="rf")
    assert result["backend"] == "rf"
    assert len(result["top_features"]) == 2
    assert result["train_sequences"] >= 1
    assert result["val_sequences"] >= 1
    assert result["val_mae"] >= 0.0
    assert result["val_rmse"] >= 0.0


def test_prepare_supervised_frame_validation_errors():
    bad = pd.DataFrame({"Time": ["a", "b"], "Vehicle Count": [1, 2]})
    with pytest.raises(ValueError, match="at least 6"):
        prepare_supervised_frame(bad)
