"""Inference helpers for single-text and batch CSV sentiment prediction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd

from src.preprocessing import preprocess_text, validate_text_input
from src.train import DEFAULT_MODEL_PATH

VALID_SENTIMENTS = ("negative", "neutral", "positive")
MAX_CSV_ROWS = 10000


@lru_cache(maxsize=2)
def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the trained scikit-learn Pipeline from disk with clear error handling."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. Run 'python -m src.train' first."
        )
    return joblib.load(path)


def predict_single(text: object, model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Validate and classify a single English text string."""
    validated = validate_text_input(text)
    pipeline = load_model(str(model_path))

    sentiment = str(pipeline.predict([validated])[0])
    probabilities: Dict[str, float] | None = None
    confidence: float | None = None

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([validated])[0]
        classes = [str(c) for c in pipeline.classes_]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        confidence = round(float(max(probs)), 4)

    return {
        "text": validated,
        "cleaned_text": preprocess_text(validated),
        "sentiment": sentiment,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def validate_csv_dataframe(
    df: pd.DataFrame,
    text_column: str = "text",
    max_rows: int = MAX_CSV_ROWS,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Validate uploaded CSV DataFrame and separate valid rows from invalid/empty rows."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Uploaded CSV file is empty.")
    if text_column not in df.columns:
        raise ValueError(
            f"Required column '{text_column}' not found. Available columns: {list(df.columns)}."
        )
    if len(df) > max_rows:
        raise ValueError(
            f"CSV contains {len(df)} rows, exceeding the limit of {max_rows} rows."
        )

    result = df.copy()
    valid_flags = []
    errors = []

    for val in result[text_column]:
        if pd.isna(val):
            valid_flags.append(False)
            errors.append("Missing value")
            continue
        try:
            validate_text_input(str(val))
            valid_flags.append(True)
            errors.append("")
        except (TypeError, ValueError) as exc:
            valid_flags.append(False)
            errors.append(str(exc))

    result["_is_valid"] = valid_flags
    result["validation_error"] = errors
    stats = {
        "total_rows": int(len(result)),
        "valid_rows": int(sum(valid_flags)),
        "invalid_rows": int(len(result) - sum(valid_flags)),
    }
    if stats["valid_rows"] == 0:
        raise ValueError("No valid non-empty text rows were found in the uploaded CSV.")
    return result, stats


def predict_batch(
    df: pd.DataFrame,
    text_column: str = "text",
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate a CSV DataFrame and run batch sentiment predictions on valid rows."""
    validated_df, stats = validate_csv_dataframe(df, text_column=text_column)
    pipeline = load_model(str(model_path))

    valid_mask = validated_df["_is_valid"]
    valid_texts = validated_df.loc[valid_mask, text_column].astype(str).str.strip().tolist()

    preds = [str(p) for p in pipeline.predict(valid_texts)]
    validated_df["predicted_sentiment"] = "invalid_input"
    validated_df.loc[valid_mask, "predicted_sentiment"] = preds

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(valid_texts)
        validated_df["confidence"] = None
        validated_df.loc[valid_mask, "confidence"] = [round(float(row.max()), 4) for row in probs]

    validated_df = validated_df.drop(columns=["_is_valid"])
    sentiment_counts = (
        validated_df.loc[validated_df["predicted_sentiment"].isin(VALID_SENTIMENTS), "predicted_sentiment"]
        .value_counts()
        .to_dict()
    )
    summary = {**stats, "sentiment_counts": sentiment_counts}
    return validated_df, summary
