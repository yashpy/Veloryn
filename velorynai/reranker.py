"""Second-stage reranker.

The retriever is a fast bag-of-words cosine match: every term counts equally and word
order is ignored. The reranker takes its candidate pool and rescores each document on:

  * IDF-weighted query coverage: matching a rare term matters more than a common one, and
  * phrase coverage: adjacent query terms that are also adjacent in the document,

then blends that with the first-stage score. It is deterministic and dependency-free. Any
object with the same `rerank` signature (such as a cross-encoder) can replace it.
"""

from __future__ import annotations

import math
from typing import List, Protocol, Sequence

from .retriever import Retrieved, _tokens


class Reranker(Protocol):
    def rerank(self, query: str, candidates: Sequence[Retrieved]) -> List[Retrieved]: ...


def _stem(token: str) -> str:
    """Tiny suffix stripper so 'refunds' matches 'refund' and 'shipping' matches 'shipped'."""
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    if len(token) > 3 and token[-1] == token[-2]:
        token = token[:-1]
    return token[:-1] if len(token) > 3 and token.endswith("e") else token


def _terms(text: str) -> List[str]:
    return [_stem(t) for t in _tokens(text)]


class LexicalReranker:
    def __init__(self, retrieval_weight: float = 0.4, coverage_weight: float = 0.4, phrase_weight: float = 0.2):
        self.retrieval_weight = retrieval_weight
        self.coverage_weight = coverage_weight
        self.phrase_weight = phrase_weight

    def rerank(self, query: str, candidates: Sequence[Retrieved]) -> List[Retrieved]:
        """Reorder candidates best first. Each keeps its first-stage `score`."""
        q_terms = _terms(query)
        if not q_terms or not candidates:
            return list(candidates)

        docs = [_terms(c.doc.text) for c in candidates]
        doc_sets = [set(d) for d in docs]
        n = len(docs)
        idf = {t: math.log(1 + n / (1 + sum(t in s for s in doc_sets))) for t in set(q_terms)}
        total_idf = sum(idf.values())
        q_pairs = set(zip(q_terms, q_terms[1:]))
        top = max(c.score for c in candidates) or 1.0

        def relevance(i: int) -> float:
            coverage = sum(w for t, w in idf.items() if t in doc_sets[i]) / total_idf
            pairs = set(zip(docs[i], docs[i][1:]))
            phrase = len(q_pairs & pairs) / len(q_pairs) if q_pairs else 0.0
            return (
                self.retrieval_weight * candidates[i].score / top
                + self.coverage_weight * coverage
                + self.phrase_weight * phrase
            )

        # sorted() is stable, so ties keep retrieval order.
        return [candidates[i] for i in sorted(range(n), key=relevance, reverse=True)]
