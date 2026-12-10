"""Text preprocessing utilities for SentimentAI.

Implements normalization, contraction expansion, URL/HTML/mention cleanup,
tokenization, negation-preserving stop-word removal, and WordNet lemmatization.
"""

from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_LOCAL_NLTK_DIR = str(Path(__file__).resolve().parent.parent / "nltk_data")
if _LOCAL_NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, _LOCAL_NLTK_DIR)

MAX_TEXT_LENGTH = 5000

# Words whose removal reverses or weakens sentiment polarity.
NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "neither",
        "none",
        "nobody",
        "nothing",
        "nowhere",
        "hardly",
        "scarcely",
        "barely",
        "without",
        "against",
    }
)

# Common English contractions mapped before tokenization so negations survive.
CONTRACTIONS = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "cannot": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "we'll": "we will",
    "they'll": "they will",
    "i'd": "i would",
    "you'd": "you would",
    "we'd": "we would",
    "they'd": "they would",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b"
)
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def ensure_nltk_resources(download_if_missing: bool = False) -> None:
    """Verify required NLTK corpora/tokenizers, optionally downloading them."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            if download_if_missing:
                Path(_LOCAL_NLTK_DIR).mkdir(parents=True, exist_ok=True)
                nltk.download(name, download_dir=_LOCAL_NLTK_DIR, quiet=True)


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """Return English stop-words while preserving negation cues."""
    try:
        base = set(stopwords.words("english"))
    except LookupError:
        base = set(ENGLISH_STOP_WORDS)
    return frozenset(base - NEGATION_WORDS)


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer | None:
    """Return a cached WordNetLemmatizer if WordNet data is available."""
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("running", pos="v")
        return lemmatizer
    except LookupError:
        return None


def validate_text_input(text: object, max_length: int = MAX_TEXT_LENGTH) -> str:
    """Validate single user text input and return stripped string.

    Raises:
        TypeError: If input is not a string.
        ValueError: If text is empty, whitespace-only, too long, or has no alphabetic tokens.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text as str, got {type(text).__name__}.")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty or whitespace-only.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Input text exceeds maximum length of {max_length} characters (got {len(cleaned)})."
        )
    if not re.search(r"[a-zA-Z]", cleaned):
        raise ValueError("Input text must contain at least one alphabetic word.")
    return cleaned


def normalize_text(text: str) -> str:
    """Normalize unicode, HTML entities/tags, URLs, mentions, and contractions."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = html.unescape(normalized)
    normalized = _HTML_TAG_RE.sub(" ", normalized)
    normalized = _URL_RE.sub(" ", normalized)
    normalized = _MENTION_RE.sub(" ", normalized)
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = normalized.lower()
    normalized = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], normalized)
    # Keep hashtag words (e.g., #awesome -> awesome) while dropping symbols.
    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_text(text: str) -> List[str]:
    """Tokenize normalized text using NLTK word_tokenize with regex fallback."""
    if not text:
        return []
    try:
        return word_tokenize(text)
    except LookupError:
        return text.split()


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatize tokens with WordNet (verb then noun pass) when available."""
    lemmatizer = _get_lemmatizer()
    if lemmatizer is None:
        return tokens
    result: List[str] = []
    for token in tokens:
        lemma = lemmatizer.lemmatize(token, pos="v")
        if lemma == token:
            lemma = lemmatizer.lemmatize(token, pos="n")
        result.append(lemma)
    return result


def preprocess_text(text: object) -> str:
    """Full NLP preprocessing pipeline returning space-joined clean lemmas.

    Returns an empty string for None/missing values inside DataFrames; raises
    TypeError if a non-string non-null object is explicitly passed.
    """
    if text is None or (isinstance(text, float) and text != text):
        return ""
    if not isinstance(text, str):
        raise TypeError(f"Expected str or None, got {type(text).__name__}.")

    normalized = normalize_text(text)
    if not normalized:
        return ""

    stop_words = get_stopwords()
    tokens = tokenize_text(normalized)
    filtered = [tok for tok in tokens if tok not in stop_words and (len(tok) > 1 or tok in NEGATION_WORDS)]
    lemmatized = lemmatize_tokens(filtered)
    return " ".join(lemmatized)


def preprocess_corpus(texts: List[str]) -> List[str]:
    """Preprocess an iterable of text strings."""
    return [preprocess_text(t) for t in texts]
