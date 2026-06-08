"""Answer extraction and verification utilities for math datasets."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional


_BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_ANSWER_PATTERN = re.compile(r"####\s*([^\n]+)")
_NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d[\d,]*(?:\.\d+)?)?")


def normalize_answer_text(text: object) -> str:
    """Normalize a candidate answer string for numeric parsing."""

    if text is None:
        return ""
    value = str(text).strip()
    value = value.replace(",", "")
    value = value.replace("$", "")
    value = value.replace("%", "")
    value = value.strip(". ")
    return value


def extract_gsm8k_gold(answer_text: object) -> Optional[str]:
    """Extract the gold numeric answer from GSM8K's '#### answer' format."""

    text = "" if answer_text is None else str(answer_text)
    match = _HASH_ANSWER_PATTERN.search(text)
    if match:
        return normalize_answer_text(match.group(1))
    return extract_final_number(text)


def extract_final_number(text: object) -> Optional[str]:
    """Extract the most likely final numeric answer from model output."""

    if text is None:
        return None
    value = str(text)

    hash_match = _HASH_ANSWER_PATTERN.search(value)
    if hash_match:
        return normalize_answer_text(hash_match.group(1))

    boxed_matches = _BOXED_PATTERN.findall(value)
    if boxed_matches:
        boxed_number = _last_number(boxed_matches[-1])
        if boxed_number is not None:
            return boxed_number

    return _last_number(value)


def _last_number(text: str) -> Optional[str]:
    matches = _NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return normalize_answer_text(matches[-1])


def _to_decimal(value: object) -> Optional[Decimal]:
    normalized = normalize_answer_text(value)
    if not normalized:
        return None
    try:
        if "/" in normalized:
            fraction = Fraction(normalized.replace(" ", ""))
            return Decimal(fraction.numerator) / Decimal(fraction.denominator)
        return Decimal(normalized)
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def numeric_answers_equal(predicted: object, gold: object, tolerance: Decimal = Decimal("0.0001")) -> bool:
    """Compare numeric answers after normalizing decimals and fractions."""

    pred_decimal = _to_decimal(predicted)
    gold_decimal = _to_decimal(gold)
    if pred_decimal is None or gold_decimal is None:
        return normalize_answer_text(predicted) == normalize_answer_text(gold)
    return abs(pred_decimal - gold_decimal) <= tolerance


def is_correct_completion(completion: object, gold_answer: object) -> bool:
    """Return whether a model completion matches the gold final answer."""

    predicted = extract_final_number(completion)
    gold = extract_gsm8k_gold(gold_answer)
    if predicted is None or gold is None:
        return False
    return numeric_answers_equal(predicted, gold)

