"""Held-out test evaluation, visualization, and error analysis for SentimentAI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_loader import PROJECT_ROOT, load_processed_data
from src.train import CANDIDATES_PATH, DEFAULT_MODEL_PATH, TRAINING_SUMMARY_PATH

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics" / "evaluation_metrics.json"
LABELS_ORDER = ["negative", "neutral", "positive"]


def _plot_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    """Save bar chart comparing train and test sentiment class distributions."""
    counts = pd.DataFrame(
        {
            "Train": train_df["sentiment"].value_counts().reindex(LABELS_ORDER, fill_value=0),
            "Test": test_df["sentiment"].value_counts().reindex(LABELS_ORDER, fill_value=0),
        }
    )
    ax = counts.plot(kind="bar", figsize=(7, 4.5), color=["#2b6cb0", "#63b3ed"], edgecolor="black")
    ax.set_title("Dataset Class Distribution (Train vs Test)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("Number of Samples")
    ax.set_xticklabels([lbl.capitalize() for lbl in LABELS_ORDER], rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_model_comparison(comparison: List[Dict[str, Any]], out_path: Path) -> None:
    """Save grouped bar chart comparing CV Macro F1, Test Accuracy, and Test Macro F1."""
    df = pd.DataFrame(comparison).set_index("model")[
        ["cv_macro_f1", "test_accuracy", "test_macro_f1"]
    ]
    df.columns = ["CV Macro F1", "Test Accuracy", "Test Macro F1"]

    ax = df.plot(
        kind="bar",
        figsize=(8, 4.8),
        color=["#4c51bf", "#38a169", "#dd6b20"],
        edgecolor="black",
    )
    ax.set_title("Classical ML Model Comparison", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticklabels(df.index, rotation=12, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_confusion_matrix(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    """Save annotated confusion matrix heatmap."""
    plt.figure(figsize=(6.4, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[lbl.capitalize() for lbl in LABELS_ORDER],
        yticklabels=[lbl.capitalize() for lbl in LABELS_ORDER],
        cbar=True,
    )
    plt.title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _extract_misclassifications(
    texts: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Collect representative misclassified test examples for error analysis."""
    errors: List[Dict[str, Any]] = []
    for idx, (text, actual, pred) in enumerate(zip(texts, y_true, y_pred)):
        if actual == pred:
            continue
        conf = float(np.max(y_proba[idx])) if y_proba is not None else None
        errors.append(
            {
                "text": text,
                "actual": str(actual),
                "predicted": str(pred),
                "confidence": round(conf, 4) if conf is not None else None,
            }
        )
    # Sort by confidence descending so high-confidence mistakes are easiest to inspect
    errors.sort(key=lambda item: item["confidence"] or 0.0, reverse=True)
    return errors[:limit]


def evaluate_models(
    model_path: Path = DEFAULT_MODEL_PATH,
    candidates_path: Path = CANDIDATES_PATH,
    metrics_path: Path = METRICS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, Any]:
    """Evaluate selected and candidate models on the held-out test split."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run src/train.py first.")

    train_df, test_df, dataset_summary = load_processed_data()
    training_summary = (
        json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
        if TRAINING_SUMMARY_PATH.exists()
        else {}
    )
    selected_name = training_summary.get("selected_model", "Selected Pipeline")

    best_pipeline = joblib.load(model_path)
    candidates = joblib.load(candidates_path) if candidates_path.exists() else {selected_name: best_pipeline}

    X_test = test_df["text"].tolist()
    y_test = test_df["sentiment"].values

    comparison_rows: List[Dict[str, Any]] = []
    cv_lookup = training_summary.get("candidates", {})

    for name, pipe in candidates.items():
        preds = pipe.predict(X_test)
        comparison_rows.append(
            {
                "model": name,
                "cv_macro_f1": cv_lookup.get(name, {}).get("cv_macro_f1"),
                "cv_accuracy": cv_lookup.get(name, {}).get("cv_accuracy"),
                "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "test_macro_precision": round(
                    float(precision_score(y_test, preds, average="macro", zero_division=0)), 4
                ),
                "test_macro_recall": round(
                    float(recall_score(y_test, preds, average="macro", zero_division=0)), 4
                ),
                "test_macro_f1": round(
                    float(f1_score(y_test, preds, average="macro", zero_division=0)), 4
                ),
                "test_weighted_f1": round(
                    float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4
                ),
            }
        )

    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test) if hasattr(best_pipeline, "predict_proba") else None
    cm = confusion_matrix(y_test, y_pred, labels=LABELS_ORDER)
    report_dict = classification_report(
        y_test, y_pred, labels=LABELS_ORDER, output_dict=True, zero_division=0
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    _plot_class_distribution(train_df, test_df, figures_dir / "class_distribution.png")
    _plot_model_comparison(comparison_rows, figures_dir / "model_comparison.png")
    _plot_confusion_matrix(cm, selected_name, figures_dir / "confusion_matrix.png")

    evaluation_payload = {
        "selected_model": selected_name,
        "supports_probabilities": y_proba is not None,
        "test_samples": int(len(test_df)),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_precision": round(
                float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
            ),
            "macro_recall": round(
                float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
            ),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(
                float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
        },
        "classification_report": report_dict,
        "confusion_matrix": {
            "labels": LABELS_ORDER,
            "matrix": cm.tolist(),
        },
        "model_comparison": comparison_rows,
        "dataset_summary": dataset_summary,
        "training_summary": training_summary,
        "misclassifications": _extract_misclassifications(X_test, y_test, y_pred, y_proba, limit=10),
    }

    metrics_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")
    return evaluation_payload


if __name__ == "__main__":
    results = evaluate_models()
    print(json.dumps(results["metrics"], indent=2))
    print("Model comparison:", json.dumps(results["model_comparison"], indent=2))
