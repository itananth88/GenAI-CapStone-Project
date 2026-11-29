"""Financial entity extraction (Module 4: NER).

Uses spaCy's free `en_core_web_sm` model when installed and always adds
finance-specific regex entities that generic NER misses (crore/lakh amounts,
fiscal periods, ratios).
"""

from __future__ import annotations

import re
from functools import lru_cache

FIN_PATTERNS = {
    "MONEY": r"(?:₹|Rs\.?|INR|\$|USD)\s?[\d,]+(?:\.\d+)?\s?(?:crore|cr|lakh|million|billion|bn|mn)?"
    r"|[\d,]+(?:\.\d+)?\s?(?:crore|lakh)\b",
    "PERCENT": r"-?\d+(?:\.\d+)?\s?(?:%|per\s?cent|bps|basis points)",
    "FISCAL_PERIOD": r"\b(?:Q[1-4]|H[1-2])\s+FY\d{2}(?:\d{2})?(?:-\d{2})?|\bFY\d{4}-\d{2}\b|\bFY\d{2}\b",
    "METRIC": r"\b(?:GNPA|NNPA|CRAR|LCR|NIM|CASA|GS3|PCR|ROA|ROE|EPS|NPA|CAR|CET1|SMA)\b",
}
# Metric acronyms are case-sensitive ("PCR" is a metric, "pcr" in running text is not).
CASE_SENSITIVE = {"METRIC"}
_COMPILED = {label: re.compile(p, 0 if label in CASE_SENSITIVE else re.IGNORECASE) for label, p in FIN_PATTERNS.items()}


@lru_cache(maxsize=1)
def _spacy():
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:  # spaCy or the model not installed -> regex only
        return None


def extract_entities(text: str) -> list[dict]:
    found: dict[tuple[str, str], dict] = {}
    for label, rx in _COMPILED.items():
        for m in rx.finditer(text):
            value = m.group(0).strip()
            found.setdefault((label, value.lower()), {"text": value, "label": label, "source": "regex"})
    nlp = _spacy()
    if nlp is not None:
        for ent in nlp(text[:100_000]).ents:
            if ent.label_ in {"ORG", "PERSON", "GPE", "DATE", "LAW"}:
                found.setdefault((ent.label_, ent.text.lower()), {"text": ent.text, "label": ent.label_, "source": "spacy"})
    return list(found.values())


def entity_backend() -> str:
    return "spacy+regex" if _spacy() is not None else "regex"
