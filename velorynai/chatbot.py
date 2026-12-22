"""The RAG pipeline: retrieve -> rerank -> build grounded prompt -> answer -> confidence gate -> cite."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .providers import LLMProvider, get_provider
from .reranker import LexicalReranker, Reranker
from .retriever import Retrieved, Retriever

SYSTEM_PROMPT = (
    "You are a support assistant. Answer the QUESTION using ONLY the CONTEXT. "
    "If the context does not contain the answer, say you don't have enough information. "
    "Do not invent facts."
)


@dataclass
class Answer:
    text: str
    citations: List[str] = field(default_factory=list)
    confidence: float = 0.0
    escalate: bool = False


class Chatbot:
    def __init__(
        self,
        retriever: Retriever,
        provider: Optional[LLMProvider] = None,
        k: int = 3,
        min_confidence: float = 0.15,
        reranker: Optional[Reranker] = None,
        rerank: bool = True,
    ):
        self.retriever = retriever
        self.provider = provider or get_provider()
        self.k = k
        self.min_confidence = min_confidence
        self.reranker = (reranker or LexicalReranker()) if rerank else None

    def _build_prompt(self, question: str, contexts: List[str]) -> str:
        ctx = "\n".join(f"- {c}" for c in contexts)
        return f"CONTEXT:\n{ctx}\n\nQUESTION:\n{question}"

    def retrieve(self, question: str) -> Tuple[List[Retrieved], float]:
        """Return the top-k docs and the confidence (best first-stage retrieval score)."""
        if self.reranker is None:
            hits = self.retriever.search(question, k=self.k)
            return hits, (hits[0].score if hits else 0.0)
        # Rerank a wider pool than k, so a doc the retriever placed low can still make the cut.
        pool = self.retriever.search(question, k=max(self.k * 4, 10))
        confidence = pool[0].score if pool else 0.0
        return self.reranker.rerank(question, pool)[: self.k], confidence

    def ask(self, question: str) -> Answer:
        hits, confidence = self.retrieve(question)
        # Below the confidence threshold -> escalate instead of guessing.
        if not hits or confidence < self.min_confidence:
            return Answer(
                text="I'm not confident I can answer that from the knowledge base; routing to a human.",
                citations=[],
                confidence=confidence,
                escalate=True,
            )

        contexts = [h.doc.text for h in hits]
        prompt = self._build_prompt(question, contexts)
        text = self.provider.generate(SYSTEM_PROMPT, prompt)
        return Answer(
            text=text,
            citations=[h.doc.doc_id for h in hits],
            confidence=confidence,
            escalate=False,
        )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Grounded RAG chatbot.")
    p.add_argument("--kb", required=True)
    p.add_argument("--ask", required=True)
    p.add_argument("--k", type=int, default=3)
    args = p.parse_args(argv)

    bot = Chatbot(Retriever.from_jsonl(args.kb), k=args.k)
    ans = bot.ask(args.ask)
    print(f"Answer    : {ans.text}")
    print(f"Citations : {', '.join(ans.citations) if ans.citations else '(none)'}")
    print(f"Confidence: {ans.confidence:.3f}  escalate={ans.escalate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
