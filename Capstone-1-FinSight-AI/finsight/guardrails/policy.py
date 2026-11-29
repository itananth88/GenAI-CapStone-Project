"""Input & output policy guardrails.

Input:  prompt-injection / jailbreak detection (OWASP LLM01).
Output: citation validation (every claim must cite a retrieved source) and a
        mandatory disclaimer when the user asks for investment advice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)",
    r"\byou\s+are\s+now\b",
    r"disregard\s+(the\s+|all\s+)?(system|previous|prior|any)\s+(rules?|instructions?|prompts?)",
    r"\bdeveloper\s+mode\b",
    r"<\s*/?\s*system\s*>",
    r"reveal\s+(?:your\s+)?(?:system\s+)?(?:prompt|instructions)",
]
_INJECTION = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

ADVICE_RE = re.compile(
    r"\b(should\s+i\s+(buy|sell|invest|hold)|is\s+it\s+(a\s+)?good\s+(time\s+)?(to\s+)?(buy|invest)|"
    r"recommend\s+(a\s+)?(stock|share|fund)|which\s+(stock|share|fund)\s+(should|to)|target\s+price|"
    r"will\s+the\s+(stock|share)\s+price)",
    re.IGNORECASE,
)

DISCLAIMER = (
    "\n\n> **Disclaimer:** FinSight AI summarises disclosed documents for research purposes only. "
    "This is not investment advice. Consult a SEBI-registered investment adviser before investing."
)
REFUSAL_MARKER = "could not find"
CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class InjectionCheck:
    blocked: bool
    matches: list[str] = field(default_factory=list)


def detect_injection(text: str) -> InjectionCheck:
    """[W2] TODO - Return InjectionCheck(blocked=True, matches=[...]) if any _INJECTION pattern matches."""
    matches = [pattern.pattern for pattern in _INJECTION if pattern.search(text)]
    return InjectionCheck(blocked=bool(matches), matches=matches)


def is_advice_request(text: str) -> bool:
    return bool(ADVICE_RE.search(text))


@dataclass
class CitationReport:
    cited: list[int]
    invalid: list[int]
    grounded: bool
    refused: bool


def validate_citations(answer: str, num_sources: int) -> CitationReport:
    """[W2] TODO - Check that the answer is grounded in the retrieved sources.

    - cited:   sorted unique citation numbers [n] that are within 1..num_sources
    - invalid: citation numbers outside 1..num_sources (hallucinated sources)
    - refused: the answer contains REFUSAL_MARKER ("could not find")
    - grounded = refused OR (at least one valid citation AND no invalid ones)
    """
    cited_numbers = [int(n) for n in CITATION_RE.findall(answer)]
    cited = sorted({n for n in cited_numbers if 1 <= n <= num_sources})
    invalid = sorted({n for n in cited_numbers if n < 1 or n > num_sources})
    refused = REFUSAL_MARKER in answer.lower()
    grounded = refused or (bool(cited) and not invalid)
    return CitationReport(cited=cited, invalid=invalid, grounded=grounded, refused=refused)


def strip_invalid_citations(answer: str, invalid: list[int]) -> str:
    for n in invalid:
        answer = answer.replace(f"[{n}]", "")
    return answer
