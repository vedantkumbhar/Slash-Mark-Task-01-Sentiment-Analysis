"""Model training and cross-validation selection for SentimentAI.

Trains TF-IDF + classical ML classifiers (MultinomialNB baseline, Logistic
Regression, and Calibrated Linear SVM) using 5-fold Stratified CV on the
training split only, selects the best model by validation macro F1-score,
and saves the end-to-end preprocessing + TF-IDF + classifier pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.data_loader import PROJECT_ROOT, load_processed_data
from src.preprocessing import ensure_nltk_resources, preprocess_corpus

RANDOM_STATE = 42
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
CANDIDATES_PATH = MODELS_DIR / "candidate_models.joblib"
TRAINING_SUMMARY_PATH = MODELS_DIR / "training_summary.json"


def _build_candidates() -> Dict[str, Tuple[Any, Dict[str, list]]]:
    """Define classical ML models and hyperparameter grids."""
    return {
        "Multinomial Naive Bayes": (
            MultinomialNB(),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__alpha": [0.2, 0.5, 1.0],
            },
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {
                "tfidf__ngram_range": [(1, 2)],
                "clf__C": [0.5, 1.0, 2.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Linear SVM": (
            CalibratedClassifierCV(
                estimator=LinearSVC(random_state=RANDOM_STATE, dual="auto"),
                cv=3,
                method="sigmoid",
            ),
            {
                "tfidf__ngram_range": [(1, 2)],
                "clf__estimator__C": [0.3, 0.5, 1.0],
                "clf__estimator__class_weight": [None, "balanced"],
            },
        ),
    }


def _strip_tfidf_prefix(params: Dict[str, Any]) -> Dict[str, Any]:
    """Strip GridSearchCV 'tfidf__' prefix for standalone vectorizer construction."""
    return {k.replace("tfidf__", "", 1): v for k, v in params.items() if k.startswith("tfidf__")}


def _strip_clf_prefix(params: Dict[str, Any]) -> Dict[str, Any]:
    """Strip GridSearchCV 'clf__' prefix for classifier cloning."""
    return {k.replace("clf__", "", 1): v for k, v in params.items() if k.startswith("clf__")}


def train_and_select(
    model_path: Path = DEFAULT_MODEL_PATH,
    candidates_path: Path = CANDIDATES_PATH,
) -> Dict[str, Any]:
    """Run Stratified CV model selection on train.csv and save best pipeline."""
    ensure_nltk_resources(download_if_missing=False)
    train_df, _, _ = load_processed_data()

    # Stateless text cleaning first avoids redundant tokenization inside CV folds;
    # TF-IDF vocabulary & IDF weights are fit strictly inside each CV fold.
    cleaned_texts = preprocess_corpus(train_df["text"].tolist())
    y_train = train_df["sentiment"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = _build_candidates()

    cv_results: Dict[str, Dict[str, Any]] = {}
    fitted_candidates: Dict[str, Pipeline] = {}

    best_name = ""
    best_cv_f1 = -1.0

    for name, (estimator, param_grid) in candidates.items():
        cv_pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=25000,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=cv_pipe,
            param_grid=param_grid,
            scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
            refit="f1_macro",
            cv=cv,
            n_jobs=-1,
        )
        grid.fit(cleaned_texts, y_train)

        best_idx = int(grid.best_index_)
        mean_f1 = float(grid.cv_results_["mean_test_f1_macro"][best_idx])
        std_f1 = float(grid.cv_results_["std_test_f1_macro"][best_idx])
        mean_acc = float(grid.cv_results_["mean_test_accuracy"][best_idx])

        cv_results[name] = {
            "cv_macro_f1": round(mean_f1, 4),
            "cv_macro_f1_std": round(std_f1, 4),
            "cv_accuracy": round(mean_acc, 4),
            "best_params": {k: str(v) for k, v in grid.best_params_.items()},
        }

        # Package an end-to-end raw-text Pipeline fit on the full training set
        tfidf_params = _strip_tfidf_prefix(grid.best_params_)
        clf_params = _strip_clf_prefix(grid.best_params_)
        clf_clone = estimator.set_params(**clf_params)
        end_to_end = Pipeline(
            [
                ("preprocess", FunctionTransformer(preprocess_corpus, validate=False)),
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=25000,
                        min_df=2,
                        sublinear_tf=True,
                        **tfidf_params,
                    ),
                ),
                ("clf", clf_clone),
            ]
        )
        end_to_end.fit(train_df["text"].tolist(), y_train)
        fitted_candidates[name] = end_to_end

        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_name = name

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_candidates[best_name], model_path, compress=3)
    joblib.dump(fitted_candidates, candidates_path, compress=3)

    summary = {
        "random_state": RANDOM_STATE,
        "cv_folds": 5,
        "selection_metric": "cv_macro_f1",
        "selected_model": best_name,
        "selected_cv_macro_f1": round(float(best_cv_f1), 4),
        "candidates": cv_results,
        "classes": np.unique(y_train).tolist(),
    }
    TRAINING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_and_select()
    print(json.dumps(result, indent=2))
