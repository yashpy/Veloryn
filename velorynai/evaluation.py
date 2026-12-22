"""The evaluation harness.

Three metrics over a labeled eval set, each in [0, 1]:

  * retrieval hit-rate — did the retriever surface at least one of the expected supporting
    docs in the top-k?
  * faithfulness        — is the answer grounded in the retrieved context (token support)?
  * answer-relevance    — does the answer overlap the expected answer / question intent?

This is what turns "seems better" into a number you can gate releases on.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import List

from .chatbot import Chatbot
from .retriever import Retriever


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass
class EvalResult:
    retrieval_hit_rate: float
    faithfulness: float
    answer_relevance: float
    n: int

    def render(self) -> str:
        return (
            f"eval set size      : {self.n}\n"
            f"retrieval hit-rate : {self.retrieval_hit_rate:.2f}\n"
            f"faithfulness       : {self.faithfulness:.2f}\n"
            f"answer-relevance   : {self.answer_relevance:.2f}"
        )


def faithfulness(answer: str, contexts: List[str]) -> float:
    """Fraction of answer tokens supported by the retrieved context."""
    a = _tokens(answer)
    if not a:
        return 0.0
    ctx = set().union(*[_tokens(c) for c in contexts]) if contexts else set()
    return len(a & ctx) / len(a)


def answer_relevance(answer: str, expected: str) -> float:
    a, e = _tokens(answer), _tokens(expected)
    if not e:
        return 0.0
    return len(a & e) / len(e)


def evaluate(kb_path: str, eval_path: str, k: int = 3) -> EvalResult:
    retriever = Retriever.from_jsonl(kb_path)
    bot = Chatbot(retriever, k=k)

    hits, faith, rel, n = 0.0, 0.0, 0.0, 0
    with open(eval_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            n += 1
            retrieved = retriever.search(case["question"], k=k)
            retrieved_ids = {r.doc.doc_id for r in retrieved}
            expected_ids = set(case.get("supporting_docs", []))

            if expected_ids & retrieved_ids:
                hits += 1.0

            ans = bot.ask(case["question"])
            contexts = [r.doc.text for r in retrieved]
            faith += faithfulness(ans.text, contexts)
            rel += answer_relevance(ans.text, case.get("expected_answer", ""))

    denom = max(n, 1)
    return EvalResult(hits / denom, faith / denom, rel / denom, n)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="RAG evaluation harness.")
    p.add_argument("--kb", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--k", type=int, default=3)
    args = p.parse_args(argv)
    print(evaluate(args.kb, args.eval, args.k).render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
