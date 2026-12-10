"""Tests for text preprocessing, negation preservation, and input validation."""

import pytest

from src.preprocessing import (
    MAX_TEXT_LENGTH,
    normalize_text,
    preprocess_text,
    validate_text_input,
)


def test_normalize_removes_urls_html_and_mentions():
    raw = "Check @user <br/> https://example.com &amp; <b>great</b> service!"
    cleaned = normalize_text(raw)
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "br" not in cleaned
    assert "user" not in cleaned
    assert "great" in cleaned
    assert "service" in cleaned


def test_negation_and_contraction_preservation():
    processed = preprocess_text("The crust isn't good and I don't never recommend it.")
    tokens = processed.split()
    assert "not" in tokens
    assert "never" in tokens
    assert "good" in tokens


def test_lemmatization_and_whitespace():
    processed = preprocess_text("   Amazing   burgers   were   served   quickly!  ")
    assert "  " not in processed
    assert processed == processed.strip()
    assert "burger" in processed.split()


@pytest.mark.parametrize("bad_text", ["", "   \n\t  ", "!!! ??? 12345 @@@"])
def test_validate_text_input_rejects_empty_and_non_alpha(bad_text):
    with pytest.raises(ValueError):
        validate_text_input(bad_text)


@pytest.mark.parametrize("bad_type", [None, 123, ["great"], {"text": "ok"}])
def test_validate_text_input_rejects_non_string_types(bad_type):
    with pytest.raises(TypeError):
        validate_text_input(bad_type)


def test_validate_text_input_rejects_overly_long_text():
    too_long = "good " * (MAX_TEXT_LENGTH // 4 + 10)
    with pytest.raises(ValueError):
        validate_text_input(too_long)
