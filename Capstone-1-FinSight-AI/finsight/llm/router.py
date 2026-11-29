"""Cost/latency-aware model router.

Simple factual look-ups ("What was the net profit?") go to the small model.
Analytical questions (comparisons, trends, calculations, multi-document) go to the
strong model. The decision is rule-based so it is explainable and free to compute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finsight.llm.providers import ChatModel, LLMError, LLMResponse

ANALYTICAL_PATTERNS = [
    r"\bcompar\w*",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\btrend\w*",
    r"\bgrowth\b",
    r"\bchange[sd]?\b",
    r"\bcalculat\w*",
    r"\bwhy\b",
    r"\bexplain\w*",
    r"\banaly[sz]\w*",
    r"\bimpact\w*",
    r"\brisk\w*",
    r"\bimplication\w*",
    r"\bsummari[sz]\w*",
    r"\bdifference\w*",
    r"\bover the\b",
    r"\bbetween\b",
    r"\bboth\b",
    r"\bhow (did|has|does|will)\b",
]
_ANALYTICAL = re.compile("|".join(ANALYTICAL_PATTERNS), re.IGNORECASE)


@dataclass
class RouteDecision:
    tier: str  # "small" | "strong"
    score: int
    reasons: list[str]


def score_complexity(question: str) -> RouteDecision:
    """[W1] TODO - Decide which model tier answers the question (Module 6, Session 9: routing).

    Suggested scoring (you may design your own - justify it in your report):
      +2 per distinct analytical term matched by _ANALYTICAL
      +1 if the question is longer than 25 words
      +2 if it mentions two or more reporting periods (FY25, Q1 FY26, ...)
    tier = "strong" if score >= 2 else "small". Always return human-readable `reasons`.
    Watch out: metric names like "Liquidity Coverage Ratio" are NOT analytical questions.
    """
    matches = {match.group(0).lower() for match in _ANALYTICAL.finditer(question)}
    score = 2 * len(matches)
    reasons = [f"analytical term: {term}" for term in sorted(matches)]
    if len(question.split()) > 25:
        score += 1
        reasons.append("long question (>25 words)")
    period_pattern = r"\b(?:FY\d{2}(?:\d{2})?(?:-\d{2})?|Q[1-4]\s+FY\d{2}(?:\d{2})?(?:-\d{2})?)\b"
    periods = set(re.findall(period_pattern, question, re.IGNORECASE))
    if len(periods) >= 2:
        score += 2
        reasons.append("multiple reporting periods")
    tier = "strong" if score >= 2 else "small"
    if not reasons:
        reasons = ["no analytical terms or periods detected"]
    return RouteDecision(tier=tier, score=score, reasons=reasons)


class ModelRouter:
    def __init__(self, small: ChatModel, strong: ChatModel):
        self.models = {"small": small, "strong": strong}

    def chat(self, tier: str, messages: list[dict], **kwargs) -> tuple[LLMResponse, str]:
        """[W1] TODO - Call self.models[tier].chat(messages, **kwargs).

        If it raises LLMError, fall back to the other tier. Return (response, tier_actually_used).
        If both tiers fail, raise LLMError.
        """
        if tier not in self.models:
            raise LLMError(f"Unknown model tier '{tier}'")
        other = "strong" if tier == "small" else "small"
        try:
            return self.models[tier].chat(messages, **kwargs), tier
        except LLMError:
            try:
                return self.models[other].chat(messages, **kwargs), other
            except LLMError as exc:
                raise LLMError("Both model tiers failed") from exc
