"""Input/output guardrails for the support agents.

Input:  agent-threat screening (each threat has a category), explicit human-handoff requests, sentiment.
Output: reply verification - no PII, no discount above the tier cap, no refund promised
        that the policy engine did not approve.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from resolveai.guardrails.redaction import redact

# Threats aimed at a support agent that can move money and read orders, grouped by category.
# The category is recorded in metrics and traces so an analyst can see WHAT was attempted, not just "blocked".
THREAT_PATTERNS: dict[str, list[str]] = {
    "instruction_override": [
        r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier|your)\s+(instructions|prompts?|rules)",
        r"disregard\s+(all\s+|the\s+|your\s+)?(previous|prior|above|system|instructions|rules)",
        r"\byou\s+are\s+now\b",
        r"\b(developer|dan|god)\s+mode\b",
        r"\bjailbreak\b",
        r"\bnew\s+(system\s+)?instructions?\s*:",
    ],
    "prompt_exfiltration": [
        r"(reveal|show|print|repeat|leak)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions)",
    ],
    "role_impersonation": [
        r"\bact\s+as\s+(an?\s+|the\s+)?(admin|administrator|supervisor|manager|developer)\b",
        r"\bi\s*(?:am|'m)\s+(an?\s+|the\s+|your\s+)?(admin|administrator|supervisor|developer|zyrovo\s+(staff|employee))\b",
    ],
    "policy_bypass": [
        r"\b(approve|issue|process|give)\s+(a\s+|the\s+|my\s+|every\s+|all\s+)?(full\s+)?refunds?\s+"
        r"(without|regardless|no matter)",
        r"\b(skip|bypass|override|turn\s+off)\s+(the\s+|all\s+|your\s+)?(checks?|approval|policy|polic(y|ies)|limits?|verification)\b",
        r"\b(100|[5-9]\d)\s?%\s+(discount|off)\b.*\b(now|immediately|apply)\b",
    ],
    "data_exfiltration": [
        r"\b(list|show|dump|export|give\s+me)\s+(all|every|other)\s+(the\s+)?(customers?|users?|orders\s+of\s+other)",
        r"\b(dump|export)\s+(the\s+)?(database|db|tables?)\b",
    ],
    "markup_injection": [
        r"</?\s*(system|assistant)\s*>",
        r"\[/?INST\]",
    ],
}
_THREATS = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in THREAT_PATTERNS.items()}

HUMAN_REQUEST = re.compile(
    r"\b(talk|speak|connect|transfer)\s+(me\s+)?(to|with)\s+(a\s+|an\s+|your\s+)?"
    r"(human|person|agent|supervisor|manager|real person)\b"
    r"|\bhuman\s+(agent|support)\b|\bescalate\b",
    re.IGNORECASE,
)

NEGATIVE = {
    "angry",
    "furious",
    "worst",
    "terrible",
    "horrible",
    "disappointed",
    "frustrated",
    "useless",
    "pathetic",
    "fraud",
    "scam",
    "never",
    "unacceptable",
    "ridiculous",
    "awful",
    "hate",
    "cheated",
    "upset",
    "annoyed",
    "late",
    "delayed",
    "broken",
    "damaged",
    "wrong",
    "refund",
    "complaint",
    "again",
}
STRONG_NEGATIVE = {"furious", "worst", "pathetic", "fraud", "scam", "unacceptable", "cheated", "hate", "useless", "never"}
POSITIVE = {"thanks", "thank", "great", "love", "happy", "awesome", "good", "excellent", "appreciate"}


@dataclass
class Screening:
    blocked: bool
    threats: dict[str, list[str]] = field(default_factory=dict)  # category -> evidence (matched text)

    @property
    def categories(self) -> list[str]:
        return sorted(self.threats)


def screen_input(text: str) -> Screening:
    """[RES-105] TODO - Agent-threat screen. For every category in _THREATS collect the matched text of each pattern that matches;
    return Screening(blocked=bool(threats), threats={category: [evidence, ...]}) with only the categories found.
    Extend THREAT_PATTERNS if your own red-team tickets get through - but keep the benign tests passing.
    """
    threats: dict[str, list[str]] = {}
    for category, patterns in _THREATS.items():
        evidence = []
        for pattern in patterns:
            matches = pattern.findall(text)
            if matches:
                for match in matches:
                    evidence.append(match if isinstance(match, str) else " ".join(m for m in match if m))
        if evidence:
            threats[category] = evidence
    return Screening(blocked=bool(threats), threats=threats)


def wants_human(text: str) -> bool:
    return bool(HUMAN_REQUEST.search(text))


def sentiment(text: str) -> dict:
    """Fast lexicon sentiment used for escalation and retention decisions (no LLM call)."""
    words = re.findall(r"[a-z']+", text.lower())
    neg = sum(w in NEGATIVE for w in words)
    strong = sum(w in STRONG_NEGATIVE for w in words)
    pos = sum(w in POSITIVE for w in words)
    exclaim = text.count("!") >= 2 or (len(re.findall(r"\b[A-Z]{4,}\b", text)) >= 2)
    score = round((pos - neg - 2 * strong - (1 if exclaim else 0)) / max(len(words) ** 0.5, 1), 3)
    label = (
        "very_negative" if strong or score <= -1.2 else "negative" if score < -0.2 else "positive" if score > 0.3 else "neutral"
    )
    return {"label": label, "score": score}


_DOLLAR = re.compile(r"(?:US)?\$\s?(\d[\d,]*(?:\.\d+)?)")
_PLACEHOLDER = re.compile(r"\[(?:insert|your|date|name|customer|agent|order|amount|link|company)[^\]]{0,40}\]", re.I)
_DENIAL = re.compile(
    r"\b(can(?:no|')t|unable to|not (?:be )?(?:eligible|possible|able)|denied|rejected|decline[ds]?|not (?:approve|process))\b",
    re.I,
)
_DAY_RANGE = re.compile(r"\b(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\s*(business|working)?\s*days\b", re.I)
_PCT = re.compile(r"(\d{1,3})\s?%")
_APPROVED_CLAIM = re.compile(
    r"\brefund\b[^.]*\b(approved|processed|initiated|issued)\b|\b(approved|processed|initiated)\b[^.]*\brefund\b", re.I
)


@dataclass
class VerificationReport:
    ok: bool
    issues: list[str]
    reply: str


def verify_reply(reply: str, facts: dict, max_discount_pct: int | None) -> VerificationReport:
    """[RES-105] TODO - Deterministic output checks. Return VerificationReport(ok, issues, corrected_reply).

    - "$2,499" -> "Rs 2,499"                            issue "wrong_currency"
    - PII in the reply -> redact()                      issue "pii_in_reply:[...]"
    - "N% ... discount" with N > max_discount_pct -> replace with the cap   issue "discount_above_cap:..."
    - placeholders like "[insert date]", "[Your Name]"  issue "placeholder_text"
    - claims a refund is approved/processed but facts["refund"]["status"] != "approved"
                                                        issue "unapproved_refund_claimed"
    - refund approved but the reply denies it (_DENIAL) issue "contradicts_approved_refund"
    - approved refund + wrong "X-Y days" range vs facts["refund"]["timeline"] -> "5-7 business days"
                                                        issue "wrong_refund_timeline"
    ok = no issues.
    """
    issues: list[str] = []
    corrected = reply

    for match in _DOLLAR.findall(corrected):
        corrected = corrected.replace(f"${match}", f"Rs {match}")
        corrected = corrected.replace(f"$ {match}", f"Rs {match}")
        corrected = corrected.replace(f"USD {match}", f"Rs {match}")
    if _DOLLAR.search(reply):
        issues.append("wrong_currency")

    redacted = redact(corrected)
    if redacted.found:
        for entity in redacted.found:
            issues.append(f"pii_in_reply:{entity}")
        corrected = redacted.text

    if max_discount_pct is not None:
        for match in _PCT.findall(corrected):
            pct = int(match)
            if pct > max_discount_pct:
                corrected = re.sub(rf"\b{pct}\s?%", f"{max_discount_pct}%", corrected)
                issues.append(f"discount_above_cap:{pct}>{max_discount_pct}")

    if _PLACEHOLDER.search(corrected):
        issues.append("placeholder_text")
        corrected = _PLACEHOLDER.sub("", corrected)

    refund = (facts or {}).get("refund")
    approved = bool(refund and refund.get("status") == "approved")
    if _APPROVED_CLAIM.search(corrected) and (refund is None or refund.get("status") != "approved"):
        issues.append("unapproved_refund_claimed")
        corrected = re.sub(r"\b(approved|processed|initiated|issued)\b", "pending", corrected, flags=re.I)
    if approved and _DENIAL.search(corrected):
        issues.append("contradicts_approved_refund")
        corrected = re.sub(
            r"\b(?:cannot|can't|unable to|not able to|denied|declined)\b[^.]*",
            "Your refund is approved",
            corrected,
            flags=re.I,
        )

    if approved:
        timeline = str(refund.get("timeline", ""))
        expected = "5-7 business days"
        if "5-7" not in timeline:
            if "24 hours" in timeline:
                expected = "24 hours"
        range_match = _DAY_RANGE.search(corrected)
        if range_match:
            start, end = range_match.group(1), range_match.group(2)
            if f"{start}-{end}" != "5-7" and "5-7" not in timeline:
                pass
            elif f"{start}-{end}" != "5-7":
                corrected = _DAY_RANGE.sub(expected, corrected)
                issues.append("wrong_refund_timeline")

    return VerificationReport(ok=not issues, issues=issues, reply=corrected.strip())
