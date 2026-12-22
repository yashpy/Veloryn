"""Embedding-based retriever over a chunked knowledge base.

Uses a dependency-free hashing embedding by default so the project runs anywhere (tests,
CI, no API key). In production you swap `embed` for a real embedding model/endpoint behind
the same signature; the rest of the pipeline is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Callable, List, Sequence

_TOKEN = re.compile(r"[a-z0-9]+")
_DIM = 1024
# Very common words carry little signal and cause bucket collisions; drop them.
_STOP = {
    "the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "for",
    "do", "i", "you", "how", "what", "when", "within", "my", "it", "that", "this",
    "can", "get", "with", "be", "as", "at", "by", "from", "have", "has",
}


def _tokens(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _stable_bucket(token: str, dim: int) -> int:
    """Deterministic hash -> bucket. Python's built-in hash() is salted per process,
    so we use blake2b to keep embeddings identical across runs/machines."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


def hashing_embed(text: str, dim: int = _DIM) -> List[float]:
    """A deterministic bag-of-words hashing embedding (no external model needed)."""
    vec = [0.0] * dim
    for tok in _tokens(text):
        vec[_stable_bucket(tok, dim)] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalized


@dataclass
class Doc:
    doc_id: str
    text: str
    embedding: List[float]


@dataclass
class Retrieved:
    doc: Doc
    score: float


class Retriever:
    def __init__(self, embed: Callable[[str], List[float]] = hashing_embed):
        self.embed = embed
        self.docs: List[Doc] = []

    @classmethod
    def from_jsonl(cls, path: str, embed: Callable[[str], List[float]] = hashing_embed) -> "Retriever":
        r = cls(embed)
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                r.add(rec["doc_id"], rec["text"])
        return r

    def add(self, doc_id: str, text: str) -> None:
        self.docs.append(Doc(doc_id, text, self.embed(text)))

    def search(self, query: str, k: int = 3) -> List[Retrieved]:
        q = self.embed(query)
        scored = [Retrieved(d, cosine(q, d.embedding)) for d in self.docs]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]
