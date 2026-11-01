import os

from velorynai.chatbot import Chatbot
from velorynai.evaluation import answer_relevance, evaluate, faithfulness
from velorynai.providers import StubProvider
from velorynai.retriever import Retriever, cosine, hashing_embed

KB = os.path.join(os.path.dirname(__file__), "..", "data", "kb.jsonl")
EVAL = os.path.join(os.path.dirname(__file__), "..", "data", "eval.jsonl")


def _bot():
    return Chatbot(Retriever.from_jsonl(KB), provider=StubProvider(), k=3)


def test_embedding_is_normalized():
    v = hashing_embed("refund within thirty days")
    assert abs(cosine(v, v) - 1.0) < 1e-6


def test_retriever_ranks_relevant_doc_first():
    r = Retriever.from_jsonl(KB)
    top = r.search("how long do I have to get a refund?", k=1)[0]
    assert top.doc.doc_id == "refunds"


def test_answer_is_grounded_and_cited():
    ans = _bot().ask("What is the refund window?")
    assert "30 days" in ans.text
    assert "refunds" in ans.citations
    assert not ans.escalate


def test_low_confidence_query_escalates():
    # A question with no support in the KB should be routed to a human, not answered.
    bot = Chatbot(Retriever.from_jsonl(KB), provider=StubProvider(), k=3, min_confidence=0.9)
    ans = bot.ask("what is the airspeed velocity of an unladen swallow?")
    assert ans.escalate


def test_faithfulness_metric():
    assert faithfulness("refund within 30 days", ["you can get a refund within 30 days"]) == 1.0
    assert faithfulness("teleport to mars instantly", ["refund policy details"]) < 0.3


def test_answer_relevance_metric():
    assert answer_relevance("refund within 30 days", "refund within 30 days") == 1.0


def test_eval_harness_runs_and_scores_well_on_seed_set():
    res = evaluate(KB, EVAL, k=3)
    assert res.n == 6
    # On this clean seed set the retriever should find the supporting doc every time.
    assert res.retrieval_hit_rate >= 0.8
    assert res.faithfulness >= 0.5
