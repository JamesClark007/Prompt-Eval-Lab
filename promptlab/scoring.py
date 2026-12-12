"""Turn raw model text into labels and score them. Pure functions, no dependencies."""

from __future__ import annotations

import json
import re
import string
from typing import Optional

CATEGORIES = {"billing", "technical", "account", "shipping", "other"}
PRIORITIES = {"low", "medium", "high", "urgent"}

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Optional[dict]:
    """Return the first JSON object in a model response, or None.

    Handles ```json fences, a sentence of preamble, trailing commentary, and
    <think>...</think> reasoning traces some models emit. Uses raw_decode so
    braces inside string values (e.g. a "reasoning" field) don't break parsing.
    """
    if not text:
        return None
    text = _THINK_BLOCK.sub("", text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def normalize(label: object) -> str:
    """Lowercase and strip whitespace/punctuation so 'Billing.' == 'billing'."""
    if not isinstance(label, str):
        return ""
    return label.strip().lower().strip(string.punctuation + " ")


def score(parsed: Optional[dict], gold_category: str, gold_priority: str) -> dict:
    """Compare one parsed prediction with its gold labels."""
    if parsed is None:
        return {"valid_json": False, "valid_labels": False, "category": None, "priority": None,
                "category_ok": False, "priority_ok": False, "exact": False}
    cat, pri = normalize(parsed.get("category")), normalize(parsed.get("priority"))
    return {
        "valid_json": True,
        "valid_labels": cat in CATEGORIES and pri in PRIORITIES,
        "category": cat or None,
        "priority": pri or None,
        "category_ok": cat == gold_category,
        "priority_ok": pri == gold_priority,
        "exact": cat == gold_category and pri == gold_priority,
    }
