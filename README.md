# SentimentAI — Intelligent Text Sentiment Analyzer

**Slash Mark Artificial Intelligence Internship — Task 1 (Beginner)**

SentimentAI is an end-to-end, reproducible Natural Language Processing (NLP) and Classical Machine Learning application that classifies English text (social media posts, product reviews, and restaurant reviews) into **Positive**, **Negative**, or **Neutral** sentiment.

---

## Objectives & Requirements Covered

- **Text Preprocessing**: Unicode/HTML/URL/mention cleanup, contraction expansion (`isn't` -> `is not`), lowercase normalization, NLTK tokenization, negation-preserving stop-word removal (`not`, `no`, `never` kept), and WordNet lemmatization (`src/preprocessing.py`).
- **Feature Extraction**: TF-IDF vectorization (`unigrams + bigrams`, `sublinear_tf=True`) fit strictly inside scikit-learn `Pipeline` cross-validation folds to prevent data leakage.
- **Classical ML Comparison**: 5-fold Stratified Cross-Validation comparing Multinomial Naive Bayes (baseline), Logistic Regression, and Calibrated Linear SVM, selecting the final model by **Validation Macro F1-score** (`src/train.py`).
- **Evaluation**: Accuracy, Macro Precision/Recall/F1, Weighted F1, per-class classification report, confusion matrix, model comparison chart, and misclassification error analysis (`src/evaluate.py`).
- **Model Deployment & UI**: Serialized `joblib` pipeline (`models/sentiment_pipeline.joblib`), input/CSV validation (`src/predict.py`), and an interactive **Streamlit** dashboard (`app.py`).
- **Testing**: Automated `pytest` suite covering preprocessing, negation preservation, edge/invalid inputs, CSV validation, batch prediction, and Streamlit page smoke tests (`tests/`).

---

## System Architecture

```text
Raw Text / CSV
   │
   ▼
Input Validation (type, empty/whitespace, length, alphabetic check)
   │
   ▼
NLP Preprocessing (HTML/URL cleanup -> contractions -> tokenize -> negation-aware stopwords -> WordNet lemmatize)
   │
   ▼
TF-IDF Vectorizer (1–2 n-grams, max_features=25,000, sublinear_tf=True)
   │
   ▼
Selected Classifier (Balanced Logistic Regression, C=1.0)
   │
   ▼
Predicted Sentiment (Positive / Negative / Neutral) + Class Probabilities
```

---

## Dataset Source & Licensing

- **Dataset**: [CardiffNLP TweetEval — Sentiment](https://github.com/cardiffnlp/tweeteval) (derived from SemEval-2017 Task 4)
- **License & Redistribution**: Creative Commons Attribution 3.0 Unported (CC BY 3.0), subject to Twitter/X Terms of Service for tweet text redistribution. To respect redistribution terms and keep the repository lean, raw/processed tweet files (`data/raw/`, `data/processed/`) are excluded via `.gitignore` and fetched reproducibly from the official source using `python -m src.data_loader`; only the trained model weights (`models/sentiment_pipeline.joblib`, ~856 KB) and evaluation summaries are committed.
- **Preparation (`src/data_loader.py`)**:
  - Raw records: **59,899** (`45,615` train + `2,000` val + `12,284` test), `0` missing texts, `29` duplicate texts removed.
  - Processed splits: **47,586** train records (official train + val combined after deduplication for 5-fold Stratified CV) and **12,284** strictly held-out test records (`0` cross-split duplicates).
  - **Train Class Distribution**: Neutral `21,524` (45.2%), Positive `18,659` (39.2%), Negative `7,403` (15.6%).
  - **Test Class Distribution**: Neutral `5,937` (48.3%), Negative `3,972` (32.3%), Positive `2,375` (19.3%).

> **Note on Starter Notebook**: The original reference notebook is preserved untouched in [`Basic (1)/Basic/Sentiment_Analysis .ipynb`](Basic%20(1)/Basic/Sentiment_Analysis%20.ipynb). Compared to the starter notebook (which used Google Colab paths, binary-only labels, `CountVectorizer` before splitting, Porter stemming that stripped `"not"`, an accuracy/precision bug, and test-set tuning), SentimentAI adds genuine 3-class support, negation-aware lemmatization, leak-free `Pipeline` CV selection, and a full Streamlit interface.

---

## Project Structure

```text
Task-01-Sentiment-Analysis/
├── Basic (1)/                  # Preserved original starter notebook
├── data/
│   ├── raw/                    # Downloaded TweetEval files (gitignored)
│   └── processed/              # Cleaned train.csv, test.csv, dataset_summary.json (gitignored)
├── models/
│   ├── sentiment_pipeline.joblib
│   └── training_summary.json
├── notebooks/
│   └── sentiment_analysis.ipynb
├── reports/
│   ├── figures/                # Generated evaluation charts (PNG)
│   └── metrics/
│       └── evaluation_metrics.json
├── screenshots/                # Place genuine UI screenshots here
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_predict.py
├── app.py
├── sample_reviews.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Installation (Windows 11 / Python 3.11)

```powershell
# 1. Create and activate an isolated Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download required NLTK corpora into local ./nltk_data/
python -c "from src.preprocessing import ensure_nltk_resources; ensure_nltk_resources(download_if_missing=True)"

# 4. Download and prepare the TweetEval dataset
python -m src.data_loader
```

---

## Running Training, Evaluation, Tests & Dashboard

```powershell
# Train & select best model via 5-fold Stratified CV (train split only)
python -m src.train

# Evaluate once on held-out test split and generate metrics + charts
python -m src.evaluate

# Run automated unit, edge-case, and Streamlit smoke tests
pytest -v

# Launch the SentimentAI Streamlit web application
streamlit run app.py
```

---

## Actual Model Evaluation Results

### Cross-Validation & Held-Out Test Comparison

| Model | CV Macro F1 | CV Accuracy | Test Accuracy | Test Macro F1 | Test Weighted F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes (Baseline) | 0.5631 | 0.6180 | 0.5801 | 0.5536 | 0.5712 |
| **Logistic Regression (`C=1.0`, `balanced`)** | **0.6316** | **0.6491** | 0.5903 | **0.5869** | 0.5876 |
| Linear SVM (Calibrated, `C=0.3`) | 0.6203 | 0.6627 | **0.6036** | 0.5843 | **0.5992** |

*Logistic Regression (`class_weight="balanced"`) was selected automatically because it achieved the highest 5-fold CV Macro F1-score (`0.6316`), handling the minority `negative` class more equitably than unweighted models.*

### Selected Model Per-Class Test Performance (12,284 Held-Out Samples)

| Sentiment Class | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| Negative | 0.5438 | 0.7271 | 0.6222 | 3,972 |
| Neutral | 0.6612 | 0.5065 | 0.5736 | 5,937 |
| Positive | 0.5592 | 0.5709 | 0.5650 | 2,375 |
| **Macro Avg / Accuracy** | **0.5880** | **0.6015** | **0.5869** | **12,284** (Acc: **59.03%**) |

### Evaluation Charts

![Class Distribution](reports/figures/class_distribution.png)
![Model Comparison](reports/figures/model_comparison.png)
![Confusion Matrix](reports/figures/confusion_matrix.png)

---

## Application Screenshots

### 1. Overview Dashboard
![Overview Dashboard](screenshots/01_overview.png.png)

### 2. Single Text Analysis (Positive, Negative & Neutral)
![Single Text Positive](screenshots/Screenshot%2002_positive.png.png)
![Single Text Negative](screenshots/Screenshot%2003_negative.png.png)
![Single Text Neutral](screenshots/Screenshot%2004_neutral.png.png)

### 3. Batch CSV Analysis
![Batch CSV Analysis](screenshots/05_batch_analysis.png.png)

### 4. Model Performance & Error Analysis
![Model Performance Metrics](screenshots/06_model_performance1%20(1).png)
![Model Performance Charts and Misclassifications](screenshots/06_model_performance1%20(2).png)

---

## Basic Model Deployment Tips

1. **Bundle Preprocessing + Vectorizer + Classifier**: Saving a single scikit-learn `Pipeline` with `joblib` guarantees identical tokenization and TF-IDF vocabulary between training and serving.
2. **Validate Inputs Strictly**: Reject non-strings, empty/whitespace inputs, overly long strings, and malformed CSVs before calling `.predict()`.
3. **Monitor Distribution Drift**: Track predicted sentiment ratios in production; a sudden spike in one class can indicate domain shift.

---

## Limitations & Future Improvements

- **Domain Shift**: The model is trained on English Twitter posts (`TweetEval`); performance on long-form product/restaurant reviews, sarcasm, or domain-specific jargon may differ without in-domain fine-tuning.
- **Bag-of-Words Ceiling**: TF-IDF n-grams capture lexical cues and short negations (`not good`) well, but miss long-range context, irony, and emoji-heavy nuance.
- **Future Work**: Fine-tune on combined multi-domain review datasets (e.g., Yelp + Amazon + TweetEval) or upgrade to pretrained transformer embeddings (e.g., DistilBERT / RoBERTa).

---

## AI-Assisted Development Disclosure

Code organization, testing scaffolding, and documentation formatting were assisted using AI coding tools within Google Antigravity, with all datasets, model training runs, evaluation metrics, and test validations executed and verified locally.
