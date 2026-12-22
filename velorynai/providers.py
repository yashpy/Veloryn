"""Provider-agnostic LLM layer.

One interface, three implementations:
  * OpenAIProvider / GroqProvider — real chat-completions (OpenAI-compatible), lazily
    importing `requests` so the module loads without the dependency, and
  * StubProvider — a deterministic, offline provider that answers *only* from the supplied
    context (extractive), so tests and the eval harness run with no API key and no network.
"""

from __future__ import annotations

import os
import re
from typing import List, Protocol


class LLMProvider(Protocol):
    def generate(self, system: str, user: str) -> str: ...


class StubProvider:
    """Deterministic, grounded, offline provider.

    It extracts the sentence from the provided CONTEXT most relevant to the question. This
    makes the whole pipeline runnable and testable without an API, while still exercising
    grounding/citation/confidence logic realistically.
    """

    def generate(self, system: str, user: str) -> str:
        context = self._section(user, "CONTEXT")
        question = self._section(user, "QUESTION")
        if not context.strip():
            return "I don't have enough information to answer that."
        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
        best, best_overlap = "", -1
        for raw_sentence in re.split(r"(?<=[.!?])\s+", context):
            sentence = raw_sentence.lstrip("- ").strip()
            overlap = len(q_tokens & set(re.findall(r"[a-z0-9]+", sentence.lower())))
            if overlap > best_overlap:
                best, best_overlap = sentence, overlap
        return best or "I don't have enough information to answer that."

    @staticmethod
    def _section(text: str, header: str) -> str:
        m = re.search(rf"{header}:\n(.*?)(?:\n[A-Z]+:|\Z)", text, re.S)
        return m.group(1).strip() if m else ""


class _HTTPChatProvider:
    """Shared OpenAI-compatible HTTP client for OpenAI and Groq."""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def generate(self, system: str, user: str) -> str:
        import requests  # lazy import by design

        resp = requests.post(
            self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def OpenAIProvider(model: str = "gpt-4o") -> _HTTPChatProvider:
    return _HTTPChatProvider("https://api.openai.com/v1/chat/completions", os.environ["OPENAI_API_KEY"], model)


def GroqProvider(model: str = "llama-3.3-70b-versatile") -> _HTTPChatProvider:
    return _HTTPChatProvider("https://api.groq.com/openai/v1/chat/completions", os.environ["GROQ_API_KEY"], model)


def get_provider() -> LLMProvider:
    """Select a provider from VELORYN_PROVIDER (default: offline stub)."""
    name = os.environ.get("VELORYN_PROVIDER", "stub").lower()
    if name == "openai":
        return OpenAIProvider()
    if name == "groq":
        return GroqProvider()
    return StubProvider()
