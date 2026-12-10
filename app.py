"""SentimentAI — Intelligent Text Sentiment Analyzer (Streamlit Dashboard)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluate import FIGURES_DIR, METRICS_PATH
from src.predict import load_model, predict_batch, predict_single
from src.train import DEFAULT_MODEL_PATH

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB safety limit

SENTIMENT_STYLES = {
    "positive": {"color": "#15803d", "bg": "#dcfce7", "border": "#86efac", "label": "Positive"},
    "negative": {"color": "#b91c1c", "bg": "#fee2e2", "border": "#fca5a5", "label": "Negative"},
    "neutral": {"color": "#b45309", "bg": "#fef3c7", "border": "#fcd34d", "label": "Neutral"},
}

EXAMPLE_TEXTS = {
    "Restaurant (Positive)": "The pasta was freshly made and the staff could not have been nicer!",
    "Restaurant (Negation)": "The crust is not good and the service was painfully slow.",
    "Product (Negative)": "Battery died in two hours. Worst purchase I have made this year.",
    "Social Post (Neutral)": "The train arrives at 6:30 PM at Central Station tomorrow.",
    "Product (Positive)": "Great build quality for the price, works right out of the box.",
}

st.set_page_config(
    page_title="SentimentAI — Text Sentiment Analyzer",
    page_icon="💬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .sentiment-card {
        padding: 1rem 1.25rem;
        border-radius: 0.65rem;
        border: 1px solid;
        margin: 0.75rem 0;
    }
    .sentiment-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
    }
    .subtle-note {
        font-size: 0.9rem;
        color: #475569;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_evaluation_metrics(metrics_file: str) -> dict | None:
    path = Path(metrics_file)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_sentiment_badge(sentiment: str, confidence: float | None) -> None:
    style = SENTIMENT_STYLES.get(sentiment, SENTIMENT_STYLES["neutral"])
    conf_text = f"Confidence: <strong>{confidence:.1%}</strong>" if confidence is not None else ""
    st.markdown(
        f"""
        <div class="sentiment-card" style="background:{style['bg']};border-color:{style['border']};">
            <p class="sentiment-title" style="color:{style['color']};">
                Predicted Sentiment: {style['label']}
            </p>
            <p style="margin:0.25rem 0 0 0;color:{style['color']};">{conf_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(metrics: dict | None, model_ready: bool) -> None:
    st.title("SentimentAI — Intelligent Text Sentiment Analyzer")
    st.write(
        "A classical NLP & Machine Learning application that classifies English text "
        "(social media posts, product reviews, and restaurant reviews) into "
        "**Positive**, **Negative**, or **Neutral** sentiment."
    )

    col1, col2, col3 = st.columns(3)
    col1.success("**Positive** — Praise, satisfaction, or favorable opinion")
    col2.error("**Negative** — Complaints, criticism, or dissatisfaction")
    col3.warning("**Neutral** — Factual statements, updates, or balanced remarks")

    st.divider()
    if not model_ready or metrics is None:
        st.warning(
            "Trained model or evaluation metrics not found yet. Run "
            "`python -m src.train` and `python -m src.evaluate` from the project root."
        )
        return

    m = metrics["metrics"]
    st.subheader(f"Active Model: {metrics['selected_model']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{m['accuracy']:.2%}")
    c2.metric("Macro F1-Score", f"{m['macro_f1']:.4f}")
    c3.metric("Weighted F1-Score", f"{m['weighted_f1']:.4f}")
    c4.metric("Test Samples", f"{metrics['test_samples']:,}")

    ds = metrics.get("dataset_summary", {})
    if ds:
        st.caption(
            f"Dataset: {ds.get('dataset_name', 'N/A')} | "
            f"License: {ds.get('license', 'N/A')} | "
            f"Processed Train: {ds.get('processed_records', {}).get('train', 0):,} | "
            f"Held-out Test: {ds.get('processed_records', {}).get('test', 0):,}"
        )


def render_single_analysis(model_ready: bool) -> None:
    st.header("Single Text Sentiment Analysis")
    if not model_ready:
        st.error("Model artifact missing. Run `python -m src.train` first.")
        return

    if "single_text_input" not in st.session_state:
        st.session_state["single_text_input"] = ""

    st.write("Quick sample inputs:")
    btn_cols = st.columns(len(EXAMPLE_TEXTS))
    for idx, (label, sample) in enumerate(EXAMPLE_TEXTS.items()):
        if btn_cols[idx].button(label, use_container_width=True):
            st.session_state["single_text_input"] = sample

    user_text = st.text_area(
        "Enter English text to analyze:",
        key="single_text_input",
        height=130,
        placeholder="Type or paste a social post, product review, or restaurant review...",
    )

    if st.button("Analyze Sentiment", type="primary"):
        try:
            result = predict_single(user_text)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            st.error(f"Invalid input: {exc}")
            return

        render_sentiment_badge(result["sentiment"], result["confidence"])

        if result["probabilities"]:
            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                {
                    "Sentiment": [k.capitalize() for k in result["probabilities"].keys()],
                    "Probability": list(result["probabilities"].values()),
                }
            ).set_index("Sentiment")
            st.bar_chart(prob_df)

        with st.expander("Preprocessed NLP Tokens"):
            st.code(result["cleaned_text"] or "(no remaining tokens after stop-word filtering)")


def render_batch_analysis(model_ready: bool) -> None:
    st.header("Batch CSV Sentiment Analysis")
    if not model_ready:
        st.error("Model artifact missing. Run `python -m src.train` first.")
        return

    uploaded = st.file_uploader("Upload a CSV file containing a text column (max 5 MB)", type=["csv"])
    if uploaded is None:
        st.info("Upload a `.csv` file to classify multiple posts or reviews at once.")
        return

    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("Uploaded file exceeds the 5 MB size limit.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if raw_df.empty:
        st.error("The uploaded CSV file has no rows.")
        return

    default_col = "text" if "text" in raw_df.columns else raw_df.columns[0]
    text_col = st.selectbox(
        "Select the column containing text:",
        options=list(raw_df.columns),
        index=list(raw_df.columns).index(default_col),
    )

    if st.button("Run Batch Prediction", type="primary"):
        try:
            result_df, summary = predict_batch(raw_df, text_column=text_col)
        except (ValueError, FileNotFoundError) as exc:
            st.error(f"Batch validation error: {exc}")
            return

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", summary["total_rows"])
        c2.metric("Valid Rows Classified", summary["valid_rows"])
        c3.metric("Invalid / Skipped Rows", summary["invalid_rows"])

        if summary["sentiment_counts"]:
            st.subheader("Predicted Sentiment Distribution")
            dist_df = pd.DataFrame(
                {
                    "Sentiment": [k.capitalize() for k in summary["sentiment_counts"].keys()],
                    "Count": list(summary["sentiment_counts"].values()),
                }
            ).set_index("Sentiment")
            st.bar_chart(dist_df)

        st.subheader("Prediction Preview")
        st.dataframe(result_df.head(100), use_container_width=True)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions as CSV",
            data=csv_bytes,
            file_name="sentiment_predictions.csv",
            mime="text/csv",
        )


def render_model_performance(metrics: dict | None) -> None:
    st.header("Model Evaluation & Comparison")
    if metrics is None:
        st.warning("No evaluation metrics found. Run `python -m src.evaluate` first.")
        return

    m = metrics["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy']:.4f}")
    c2.metric("Macro Precision", f"{m['macro_precision']:.4f}")
    c3.metric("Macro Recall", f"{m['macro_recall']:.4f}")
    c4.metric("Macro F1", f"{m['macro_f1']:.4f}")
    c5.metric("Weighted F1", f"{m['weighted_f1']:.4f}")

    st.subheader("Model Comparison (CV Selection vs Held-Out Test)")
    comp_df = pd.DataFrame(metrics["model_comparison"])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Per-Class Classification Report")
    report = metrics["classification_report"]
    per_class_rows = [
        {"class": cls.capitalize(), **report[cls]}
        for cls in ("negative", "neutral", "positive")
        if cls in report
    ]
    st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True, hide_index=True)

    fig_cols = st.columns(3)
    figures = [
        ("Confusion Matrix", FIGURES_DIR / "confusion_matrix.png"),
        ("Model Comparison", FIGURES_DIR / "model_comparison.png"),
        ("Class Distribution", FIGURES_DIR / "class_distribution.png"),
    ]
    for col, (caption, fig_path) in zip(fig_cols, figures):
        if fig_path.exists():
            col.image(str(fig_path), caption=caption, use_container_width=True)

    errors = metrics.get("misclassifications", [])
    if errors:
        st.subheader("Representative Misclassifications (Error Analysis)")
        st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)


def render_about(metrics: dict | None) -> None:
    st.header("About SentimentAI")
    st.markdown(
        """
        ### NLP & ML Pipeline
        1. **Preprocessing (`src/preprocessing.py`)**: Unicode normalization, HTML/URL/mention cleanup,
           contraction expansion (`isn't` -> `is not`), lowercase conversion, NLTK tokenization,
           negation-preserving stop-word removal (`not`, `no`, `never` kept), and WordNet lemmatization.
        2. **Feature Extraction**: `TfidfVectorizer` (unigrams + bigrams, sublinear TF scaling), fit **only**
           on training folds inside a scikit-learn `Pipeline` to prevent data leakage.
        3. **Classical ML Comparison (`src/train.py`)**: 5-fold Stratified Cross-Validation comparing
           Multinomial Naive Bayes (baseline), Logistic Regression, and Calibrated Linear SVM,
           selecting the winner by validation **Macro F1-score**.

        ### Dataset & Licensing
        - **Dataset**: CardiffNLP TweetEval — Sentiment (derived from SemEval-2017 Task 4).
        - **License**: Creative Commons Attribution 3.0 Unported (CC BY 3.0).
        - **Domain Limitation**: Because the model is trained on English Twitter posts, accuracy may drop
          on long-form product reviews, restaurant reviews with heavy domain jargon, sarcasm, or non-English text.

        ### Basic Model Deployment Tips
        - Bundle preprocessing, TF-IDF, and the classifier inside a single `joblib` scikit-learn `Pipeline`
          so training and serving never drift.
        - Validate inputs (type, length, non-empty text) and CSV schemas before calling `.predict()`.
        - Monitor predicted class distributions over time to detect domain shift.
        """
    )
    if metrics:
        st.caption(f"Currently loaded evaluation from: {METRICS_PATH}")


def main() -> None:
    model_ready = DEFAULT_MODEL_PATH.exists()
    if model_ready:
        try:
            load_model(str(DEFAULT_MODEL_PATH))
        except Exception:
            model_ready = False

    metrics = load_evaluation_metrics(str(METRICS_PATH))

    st.sidebar.title("SentimentAI")
    st.sidebar.caption("Slash Mark AI Internship — Task 1")
    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Single Text Analysis", "Batch Analysis", "Model Performance", "About"],
    )

    if page == "Overview":
        render_overview(metrics, model_ready)
    elif page == "Single Text Analysis":
        render_single_analysis(model_ready)
    elif page == "Batch Analysis":
        render_batch_analysis(model_ready)
    elif page == "Model Performance":
        render_model_performance(metrics)
    else:
        render_about(metrics)


if __name__ == "__main__":
    main()
