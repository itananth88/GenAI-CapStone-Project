"""Text-similarity metrics for answer quality (Module 6, Session 10).

- rouge_l_f1:        ROUGE-L F1 (longest common subsequence) between the answer and a reference answer.
- answer_relevancy:  cosine similarity between question and answer embeddings - a RAGAS-style
                     signal that the answer actually addresses the question (no LLM call needed).

Both are dependency-free so they run in CI. For the full LLM-judged RAGAS suite see evaluation/ragas_eval.py.
"""

from __future__ import annotations

import re

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")
_CITATION = re.compile(r"\[\d+\]")


def tokens(text: str) -> list[str]:
    text = _CITATION.sub(" ", text.lower().replace("₹", " "))
    return _TOKEN.findall(text)


def lcs_length(a: list[str], b: list[str]) -> int:
    """[W2] TODO - length of the longest common subsequence of two token lists (dynamic programming)."""
    previous = [0] * (len(b) + 1)
    for item_a in a:
        current = [0]
        for j, item_b in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if item_a == item_b else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    """[W2] TODO - ROUGE-L F1 = harmonic mean of LCS/len(prediction) and LCS/len(reference),
    computed on tokens(...) of each text, rounded to 4 decimals; 0.0 when there is no overlap."""
    pred, ref = tokens(prediction), tokens(reference)
    lcs = lcs_length(pred, ref)
    if not lcs:
        return 0.0
    precision = lcs / len(pred) if pred else 0.0
    recall = lcs / len(ref) if ref else 0.0
    if not precision or not recall:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return round(float(va @ vb) / denom, 4) if denom else 0.0


def answer_relevancy(embedder, question: str, answer: str) -> float:
    return cosine(embedder.embed_query(question), embedder.embed_query(_CITATION.sub("", answer)))
