# Veloryn

**A reliability gate for data and the AI built on it.** Veloryn catches schema drift and
data-quality regressions in CI, and applies the same gate to a grounded RAG chatbot: a
broken knowledge base or a drop in evaluation scores fails the build.

```
 DATA   table ───────▶ profile ──▶ diff vs baseline ──▶ pass / block
 KB     kb.jsonl ────▶ profile ──▶ diff vs baseline ──▶ pass / block
 AI     eval set ────▶ scores ───▶ diff vs baseline ──▶ pass / block

 question ─▶ retriever ─▶ confidence gate ─▶ reranker ─▶ grounded prompt ─▶ LLM ─▶ answer + citations
                                │
                                └─▶ low confidence: route to a human
```

## Why it matters

| Problem | Veloryn |
| --- | --- |
| Data incidents are found hours later in BI/ML | Found at the pipeline step, with an explained report |
| A chatbot answers from a truncated or duplicated knowledge base | The KB is checked before the bot answers |
| A prompt or retriever change "seems better" | Scored on a labeled set and compared to a baseline |
| The model guesses when it has no support | A confidence gate routes the question to a human |

## Install and run (no API key needed)

```bash
pip install -e ".[dev]"

# Data gate
python -m examples.demo
veloryn baseline --db my.duckdb --table orders --out baseline.json
veloryn check    --db my.duckdb --table orders --baseline baseline.json

# Knowledge-base gate
veloryn kb-baseline --kb data/kb.jsonl --out data/baselines/kb.json
veloryn kb-check    --kb data/kb.jsonl --baseline data/baselines/kb.json

# Chatbot: checks the KB first, then answers with citations
veloryn ask "What is the refund window?" --kb data/kb.jsonl --baseline data/baselines/kb.json

# Eval gate
veloryn eval --kb data/kb_hard.jsonl --eval data/eval_hard.jsonl --k 1 \
  --baseline data/baselines/eval_hard.json
```

Every gate exits 0 when healthy and 1 on a regression.

To use a real model, run `pip install -e ".[providers]"` and set `VELORYN_PROVIDER=openai`
(+ `OPENAI_API_KEY`) or `VELORYN_PROVIDER=groq` (+ `GROQ_API_KEY`).

## What's in here

| Path | What it is |
| --- | --- |
| `veloryn/profiler.py` | Profiles a table into schema + per-column stats. |
| `veloryn/checks.py` | Checks: row-count drop, null spike, schema drift, freshness, uniqueness. |
| `veloryn/engine.py` | Runs the checks, builds the report, decides pass or fail. |
| `veloryn/kb_gate.py` | Runs those checks on a chatbot knowledge base. |
| `veloryn/eval_gate.py` | Fails when a RAG metric drops below its baseline. |
| `veloryn/cli.py` | The `veloryn` command. |
| `velorynai/retriever.py` | Cosine retriever over a deterministic hashing embedding; the embedder is swappable. |
| `velorynai/reranker.py` | Reranks a wider candidate pool by IDF-weighted term and phrase coverage. |
| `velorynai/chatbot.py` | The RAG pipeline: retrieve, rerank, ground, answer, cite, escalate. |
| `velorynai/evaluation.py` | Faithfulness, answer relevance, retrieval hit rate, and a reranker ablation. |
| `velorynai/providers.py` | OpenAI, Groq, and an offline deterministic stub. |
| `data/` | Sample knowledge bases, labeled eval sets, and committed baselines. |

## Results

Reranker off vs. on, over 18 documents with overlapping topics and 20 labeled questions,
using the offline provider:

| Metric | k=1, off | k=1, on | k=3, off | k=3, on |
| --- | --- | --- | --- | --- |
| Retrieval hit rate | 0.95 | **1.00** | 1.00 | 1.00 |
| Faithfulness | 1.00 | 1.00 | 1.00 | 1.00 |
| Answer relevance | 0.91 | **0.95** | 0.91 | 0.91 |

The reranker corrects the top result on one of the 20 questions. At k=3 the retriever
already finds every supporting document, so there is nothing left to gain. This is a small
synthetic set: it shows the method, not production performance. Faithfulness is a
token-overlap measure, and the offline provider copies sentences from context, so 1.00 is
expected.

Reproduce it:

```bash
python -m velorynai.evaluation --kb data/kb_hard.jsonl --eval data/eval_hard.jsonl --k 1 --compare
```

## My contribution

I designed and built Veloryn end to end: the profiler, the check library and CI gate, the
RAG pipeline with reranking, citations and a confidence gate, the provider-agnostic LLM
layer, and the evaluation harness, whose ablation measures what the reranker adds.

## License

MIT
