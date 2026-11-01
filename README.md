# Veloryn AI

**A production RAG chatbot that grounds every answer in your own knowledge base — with a
built-in evaluation harness that scores faithfulness, answer-relevance, and retrieval
hit-rate so reliability is measured, not hoped for.**

Most "chatbot" projects stop at "it calls an LLM and sometimes says something useful."
The hard part — the part that decides whether you can put it in front of customers — is
**grounding** (does the answer actually come from retrieved context?) and **evaluation**
(can you prove reliability went up when you changed a prompt or the retriever?). Veloryn AI
is built around those two things.

```
 question ─▶ retriever ─▶ reranker ─▶ prompt builder ─▶ LLM ─▶ answer + citations
   │             (embeddings + cosine)                  │
   │                                                     ▼
   └──────────────── confidence gate ──────▶ route low-confidence to a human
                                                         │
                                                  eval harness
                             (faithfulness · answer-relevance · retrieval hit-rate)
```

## Why it matters

- **Grounded answers, with citations.** The bot answers only from retrieved context and
  cites the chunks it used, so responses are auditable instead of hallucinated.
- **A confidence gate.** Low-confidence queries are routed to a human instead of guessing —
  the difference between a demo and something you can ship.
- **Measured reliability.** The eval harness turns "seems better" into numbers
  (faithfulness / relevance / hit-rate) so every prompt or retriever change is validated
  against a labeled set before release.
- **Provider-agnostic & runnable offline.** A clean `LLMProvider` interface (OpenAI / Groq /
  a deterministic local stub) means the whole pipeline — and the eval harness — runs with
  **no API key** for tests and CI.

## What's in here

| Path | What it is |
| --- | --- |
| `velorynai/retriever.py` | Embedding-based retriever (cosine similarity) over a chunked knowledge base. |
| `velorynai/providers.py` | `LLMProvider` interface + OpenAI, Groq, and offline-stub implementations. |
| `velorynai/chatbot.py` | The RAG pipeline: retrieve → rerank → build grounded prompt → answer → confidence gate → citations. |
| `velorynai/evaluation.py` | The eval harness: faithfulness, answer-relevance, retrieval hit-rate over a labeled set. |
| `data/kb.jsonl` | A small sample knowledge base. |
| `data/eval.jsonl` | A labeled eval set (question, expected supporting docs). |
| `tests/` | Unit tests for retrieval, grounding/citation, confidence gating, and the metrics. |

## Run it (no API key needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Ask a question (offline deterministic provider)
python -m velorynai.chatbot --kb data/kb.jsonl --ask "What is the refund window?"

# Run the evaluation harness against the labeled set
python -m velorynai.evaluation --kb data/kb.jsonl --eval data/eval.jsonl
```

To use a real model, set `VELORYN_PROVIDER=openai` (+ `OPENAI_API_KEY`) or
`VELORYN_PROVIDER=groq` (+ `GROQ_API_KEY`). The pipeline code does not change.

## My contribution

I designed and built the system around the two things that make RAG production-ready:

- **The RAG pipeline** — chunked-KB retrieval (embeddings + cosine), reranking, a
  grounded-prompt builder that forces answers from context, citation of the exact chunks
  used, and a **confidence gate** that routes uncertain queries to a human.
- **The provider-agnostic LLM layer** — one interface with OpenAI, Groq, and an offline
  deterministic stub, so the model is swappable for cost/latency and the whole thing runs
  without credentials in CI.
- **The evaluation harness** — faithfulness, answer-relevance, and retrieval hit-rate over a
  labeled set, which is how I validated that reranking + confidence gating raised
  reliability rather than just changing the output.

## Results / evaluation

`python -m velorynai.evaluation` reports the three metrics over the labeled set so you can
reproduce and track reliability as you change prompts/retrieval. Resume figures come from
running this harness on a fuller labeled set; the repo ships the harness and a seed set.

## License

MIT
