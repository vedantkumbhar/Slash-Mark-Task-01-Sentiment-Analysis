"""Tests for model loading, single/batch prediction, and CSV error handling."""

from pathlib import Path

import pandas as pd
import pytest

from src.predict import (
    VALID_SENTIMENTS,
    load_model,
    predict_batch,
    predict_single,
    validate_csv_dataframe,
)
from src.train import DEFAULT_MODEL_PATH


def test_missing_model_file_raises_clear_error(tmp_path: Path):
    missing = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        load_model(missing)


def test_csv_validation_rejects_empty_and_missing_column():
    with pytest.raises(ValueError):
        validate_csv_dataframe(pd.DataFrame())

    df_wrong_col = pd.DataFrame({"review": ["Nice food"]})
    with pytest.raises(ValueError):
        validate_csv_dataframe(df_wrong_col, text_column="text")


def test_csv_validation_handles_mixed_valid_and_invalid_rows():
    df = pd.DataFrame({"text": ["Great service!", "", None, "12345", "Terrible wait time."]})
    validated, stats = validate_csv_dataframe(df, text_column="text")
    assert stats["total_rows"] == 5
    assert stats["valid_rows"] == 2
    assert stats["invalid_rows"] == 3
    assert len(validated) == 5


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model artifact not present")
def test_single_prediction_contract_and_valid_labels():
    samples = [
        "Absolutely loved the food and friendly staff!",
        "Worst delivery experience ever, completely broken.",
        "The package arrived at 3 PM on Tuesday.",
    ]
    for sample in samples:
        result = predict_single(sample)
        assert result["sentiment"] in VALID_SENTIMENTS
        assert result["text"] == sample.strip()
        if result["probabilities"] is not None:
            assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-2
            assert 0.0 <= result["confidence"] <= 1.0


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model artifact not present")
def test_single_prediction_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        predict_single("   ")
    with pytest.raises(TypeError):
        predict_single(None)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model artifact not present")
def test_batch_prediction_handles_valid_and_invalid_rows():
    df = pd.DataFrame(
        {
            "text": [
                "Great product and fast shipping!",
                "   ",
                "Broken on arrival, very disappointed.",
            ]
        }
    )
    out_df, summary = predict_batch(df, text_column="text")
    assert summary["valid_rows"] == 2
    assert summary["invalid_rows"] == 1
    assert out_df.loc[0, "predicted_sentiment"] in VALID_SENTIMENTS
    assert out_df.loc[1, "predicted_sentiment"] == "invalid_input"
    assert out_df.loc[2, "predicted_sentiment"] in VALID_SENTIMENTS


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model artifact not present")
def test_streamlit_app_smoke():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py").run(timeout=20)
    assert not at.exception
    for page in ["Single Text Analysis", "Batch Analysis", "Model Performance", "About"]:
        at.sidebar.radio[0].set_value(page).run(timeout=20)
        assert not at.exception
