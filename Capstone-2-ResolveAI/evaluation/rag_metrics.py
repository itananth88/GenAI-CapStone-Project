"""RAGAS-methodology metrics for the knowledge agent (Module 7 Class 11), implemented natively.

Why not the `ragas` package? Its latest release (0.4.3) imports a module removed from
langchain-community 0.4.x and would upgrade openai / huggingface_hub underneath CrewAI and fastembed,
breaking this environment. These implementations follow the same definitions:

- faithfulness      share of the answer's statements supported by the retrieved context (LLM judge)
- answer_relevancy  cosine similarity between question and answer embeddings
- context_recall    the retrieved context contains the reference answer's key facts
"""

from __future__ import annotations

import re

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

JUDGE = """ROLE: faithfulness_judge
For each numbered STATEMENT, decide if it is directly supported by the CONTEXT.
Greetings, apologies and offers of further help count as supported. Reply with one line per statement:
"<number>: SUPPORTED" or "<number>: UNSUPPORTED". Nothing else."""


def statements(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", answer).strip())
    return [p for p in parts if len(p.split()) >= 3]


def faithfulness(answer: str, contexts: list[str], judge) -> float | None:
    """[RES-301] TODO - RAGAS-style faithfulness: split the answer with statements(); ask `judge` (prompt JUDGE) which numbered
    statements are SUPPORTED by the contexts; return supported / total (rounded to 3), None if nothing to judge.
    """
    parts = statements(answer)
    if not parts:
        return None
    numbered = "\n".join(f"{i}: {statement}" for i, statement in enumerate(parts, start=1))
    response = judge.invoke(
        [
            SystemMessage(JUDGE),
            HumanMessage(f"CONTEXT:\n{chr(10).join(contexts)}\n\nSTATEMENTS:\n{numbered}"),
        ]
    )
    verdict = response.content if hasattr(response, "content") else str(response)
    supported = sum(1 for line in verdict.splitlines() if re.match(r"^\d+\:\s*SUPPORTED\b", line.strip(), re.I))
    return round(supported / len(parts), 3)


def answer_relevancy(question: str, answer: str, embedder) -> float:
    q, a = np.asarray(embedder.embed_query(question)), np.asarray(embedder.embed_query(answer))
    denom = float(np.linalg.norm(q) * np.linalg.norm(a))
    return round(float(q @ a) / denom, 3) if denom else 0.0


def context_recall(contexts: list[str], reference_groups: list[list[str]]) -> float | None:
    if not reference_groups:
        return None
    text = " ".join(contexts).lower()
    found = sum(1 for group in reference_groups if any(k.lower() in text for k in group))
    return round(found / len(reference_groups), 3)
