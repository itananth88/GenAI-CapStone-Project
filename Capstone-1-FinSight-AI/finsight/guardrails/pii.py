"""PII detection & masking tuned for Indian financial data (DPDP Act awareness).

Masking runs on the user question *before* it reaches any LLM and on the answer
before it leaves the API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _luhn_ok(number: str) -> bool:
    """[W2] TODO - Luhn checksum so random 16-digit numbers are not mistaken for card numbers.

    Strip non-digits; valid card numbers have 13-19 digits and pass the Luhn algorithm
    (double every second digit from the right, subtract 9 if > 9, total % 10 == 0).
    """
    digits = re.sub(r"\D", "", number)
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, char in enumerate(reversed(digits)):
        digit = int(char)
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


PII_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b[2-9][0-9]{3}[- ]?[0-9]{4}[- ]?[0-9]{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]*?){13,19}\d\b"),
    "IFSC": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+91[- ]?|0)?[6-9]\d{9}(?!\d)"),
    "ACCOUNT": re.compile(r"\b(?:account(?:\s*(?:no|number))?|a/c)\s*[:#-]?\s*\d{9,18}\b", re.IGNORECASE),
    # tests/test_guardrails.py shows example inputs for each one.
    #   "AADHAAR": 12 digits, first digit 2-9, optional space/hyphen every 4 digits
    #   "CARD":    13-19 digits with optional spaces/hyphens (validate with _luhn_ok when masking)
    #   "IFSC":    4 letters + '0' + 6 alphanumerics, e.g. HDFC0001234
    #   "PHONE":   Indian mobile, optional +91 / 0 prefix, starts with 6-9, 10 digits
    #   "ACCOUNT": 'account no' / 'a/c' followed by 9-18 digits
    # Careful: financial figures such as "₹5,62,000 crore" or "FY2024-25" must NOT match.
}


@dataclass
class PIIResult:
    text: str
    found: dict[str, int]

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def mask_pii(text: str) -> PIIResult:
    """[W2] TODO - Replace every PII match with "[<LABEL>_REDACTED]" and count matches per label.

    - Apply patterns in a deliberate order (e.g. EMAIL, PAN, IFSC, ACCOUNT, CARD, AADHAAR, PHONE)
      so one long number is not classified twice.
    - CARD matches that fail _luhn_ok must be left unchanged.
    - Return PIIResult(masked_text, {"PAN": 1, ...}).
    """
    found: dict[str, int] = {}
    masked = text
    for label in ("EMAIL", "PAN", "IFSC", "ACCOUNT", "CARD", "AADHAAR", "PHONE"):
        matches = list(PII_PATTERNS[label].finditer(masked))
        for match in reversed(matches):
            value = match.group(0)
            if label == "CARD" and not _luhn_ok(value):
                continue
            masked = masked[: match.start()] + f"[{label}_REDACTED]" + masked[match.end() :]
            found[label] = found.get(label, 0) + 1
    return PIIResult(masked, found)
