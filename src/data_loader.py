"""Dataset acquisition, validation, deduplication, and preparation for SentimentAI.

Uses the public CardiffNLP TweetEval Sentiment benchmark (derived from SemEval-2017 Task 4):
- Source: https://github.com/cardiffnlp/tweeteval
- License: Creative Commons Attribution 3.0 Unported (CC BY 3.0)
- Labels: 0 -> negative, 1 -> neutral, 2 -> positive
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment"
LABEL_MAP: Dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}
SPLITS = ("train", "val", "test")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def download_tweeteval_sentiment(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download raw TweetEval sentiment text and label files into data/raw/."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for suffix in ("text", "labels"):
            filename = f"{split}_{suffix}.txt"
            dest = raw_dir / filename
            if dest.exists() and not force:
                continue
            url = f"{BASE_URL}/{filename}"
            urllib.request.urlretrieve(url, dest)
    return raw_dir


def _load_split(raw_dir: Path, split: str) -> pd.DataFrame:
    """Read paired text and label files for one split into a DataFrame."""
    text_path = raw_dir / f"{split}_text.txt"
    label_path = raw_dir / f"{split}_labels.txt"
    if not text_path.exists() or not label_path.exists():
        raise FileNotFoundError(
            f"Missing raw dataset files for '{split}' in {raw_dir}. Run download first."
        )

    texts = text_path.read_text(encoding="utf-8").splitlines()
    labels = label_path.read_text(encoding="utf-8").splitlines()
    if len(texts) != len(labels):
        raise ValueError(
            f"Mismatched line counts in {split}: {len(texts)} texts vs {len(labels)} labels."
        )

    df = pd.DataFrame({"text": texts, "label_id": [int(x.strip()) for x in labels]})
    df["sentiment"] = df["label_id"].map(LABEL_MAP)
    if df["sentiment"].isna().any():
        raise ValueError(f"Unknown label IDs found in {split} split.")
    df["split"] = split
    return df


def prepare_datasets(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force_download: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Download, clean, deduplicate, and save train/test datasets and summary stats.

    Combines official train + val splits into train.csv (for Stratified K-Fold CV)
    and keeps official test.csv strictly held out, removing any duplicate texts
    within splits and across train/test to prevent data leakage.
    """
    download_tweeteval_sentiment(raw_dir=raw_dir, force=force_download)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_raw = _load_split(raw_dir, "train")
    val_raw = _load_split(raw_dir, "val")
    test_raw = _load_split(raw_dir, "test")

    combined_raw = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)
    raw_missing = int(combined_raw["text"].isna().sum() + (combined_raw["text"].str.strip() == "").sum())
    raw_duplicates = int(combined_raw["text"].str.strip().duplicated().sum())

    train_df = pd.concat([train_raw, val_raw], ignore_index=True)
    test_df = test_raw.copy()

    # Clean whitespace and drop empty entries
    for frame in (train_df, test_df):
        frame["text"] = frame["text"].astype(str).str.strip()
    train_df = train_df[train_df["text"] != ""].drop_duplicates(subset=["text"]).reset_index(drop=True)
    test_df = test_df[test_df["text"] != ""].drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Prevent train-test leakage by removing any test text already present in train
    train_texts = set(train_df["text"])
    leakage_removed = int(test_df["text"].isin(train_texts).sum())
    test_df = test_df[~test_df["text"].isin(train_texts)].reset_index(drop=True)

    train_df[["text", "sentiment", "label_id"]].to_csv(processed_dir / "train.csv", index=False)
    test_df[["text", "sentiment", "label_id"]].to_csv(processed_dir / "test.csv", index=False)

    summary = {
        "dataset_name": "TweetEval — Sentiment (SemEval-2017 Task 4)",
        "source_url": "https://github.com/cardiffnlp/tweeteval",
        "license": "Creative Commons Attribution 3.0 Unported (CC BY 3.0)",
        "domain": "English social media posts (Twitter)",
        "raw_records": {
            "train": int(len(train_raw)),
            "val": int(len(val_raw)),
            "test": int(len(test_raw)),
            "total": int(len(combined_raw)),
        },
        "raw_missing_or_empty": raw_missing,
        "raw_duplicate_texts": raw_duplicates,
        "cross_split_leakage_removed": leakage_removed,
        "processed_records": {
            "train": int(len(train_df)),
            "test": int(len(test_df)),
            "total": int(len(train_df) + len(test_df)),
        },
        "class_distribution": {
            "train": train_df["sentiment"].value_counts().to_dict(),
            "test": test_df["sentiment"].value_counts().to_dict(),
        },
    }
    (processed_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return train_df, test_df, summary


def load_processed_data(processed_dir: Path = PROCESSED_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load processed train/test DataFrames and dataset summary JSON."""
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    summary_path = processed_dir / "dataset_summary.json"
    if not train_path.exists() or not test_path.exists():
        return prepare_datasets(processed_dir=processed_dir)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return train_df, test_df, summary


if __name__ == "__main__":
    _, _, info = prepare_datasets()
    print(json.dumps(info, indent=2))
