import json
from dataclasses import replace
from pathlib import Path

import pytest

from velorynai.chatbot import Chatbot
from velorynai.evaluation import evaluate
from velorynai.reranker import LexicalReranker
from velorynai.retriever import Retriever
from veloryn.checks import Severity
from veloryn.cli import main
from veloryn.eval_gate import check_eval
from veloryn.kb_gate import check_kb, profile_kb

DATA = Path(__file__).parent.parent / "data"
KB, KB_BASE = str(DATA / "kb.jsonl"), str(DATA / "baselines" / "kb.json")
HARD = (str(DATA / "kb_hard.jsonl"), str(DATA / "eval_hard.jsonl"))


def _docs():
    return [json.loads(line) for line in open(KB)]


def _write(tmp_path, docs):
    path = tmp_path / "kb.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in docs))
    return str(path)


def test_reranker_fixes_a_retrieval_miss():
    r, q = Retriever.from_jsonl(HARD[0]), "When will my refund money arrive?"
    assert Chatbot(r, k=1, rerank=False).ask(q).citations != ["refund_timing"]
    assert Chatbot(r, k=1).ask(q).citations == ["refund_timing"]


def test_reranker_keeps_every_candidate_and_handles_empty_input():
    r = Retriever.from_jsonl(KB)
    pool = r.search("refund", k=6)
    out = LexicalReranker().rerank("refund", pool)
    assert sorted(h.doc.doc_id for h in out) == sorted(h.doc.doc_id for h in pool)
    assert LexicalReranker().rerank("refund", []) == []


def test_rerank_does_not_change_confidence():
    r, q = Retriever.from_jsonl(HARD[0]), "When will my refund money arrive?"
    assert Chatbot(r, k=1).ask(q).confidence == Chatbot(r, k=1, rerank=False).ask(q).confidence


def test_kb_gate_passes_unchanged_kb():
    assert not check_kb(profile_kb(KB), KB).findings


@pytest.mark.parametrize("break_kb, check", [
    (lambda d: d[:3], "row_count_drop"),
    (lambda d: d + [d[0]], "uniqueness"),
    (lambda d: [{**d[0], "text": None}] + d[1:], "null_spike"),
    (lambda d: [{"doc_id": x["doc_id"]} for x in d], "schema_drift"),
])
def test_kb_gate_blocks_bad_kb(tmp_path, break_kb, check):
    report = check_kb(profile_kb(KB), _write(tmp_path, break_kb(_docs())))
    assert check in {f.check for f in report.findings if f.severity is Severity.FAIL}


def test_uniqueness_catches_one_duplicate_in_a_large_kb(tmp_path):
    docs = [{"doc_id": f"d{i}", "text": f"text {i}"} for i in range(5000)]
    base = profile_kb(_write(tmp_path, docs))
    assert check_kb(base, _write(tmp_path, docs + [docs[0]])).failed


def test_eval_gate_fails_on_drop_and_allows_small_change():
    base = evaluate(*HARD, k=1)
    assert not check_eval(base, base).findings
    assert not check_eval(base, replace(base, faithfulness=base.faithfulness - 0.05)).failed
    assert check_eval(base, replace(base, retrieval_hit_rate=0.5)).failed


def test_eval_gate_warns_when_settings_differ():
    base = evaluate(*HARD, k=1)
    report = check_eval(base, replace(base, k=3))
    assert not report.failed and report.findings[0].severity is Severity.WARN


def test_cli_ask_answers_only_from_healthy_kb(tmp_path, capsys):
    q = "What is the refund window?"
    assert main(["ask", q, "--kb", KB, "--baseline", KB_BASE]) == 0
    assert "30 days" in capsys.readouterr().out
    assert main(["ask", q, "--kb", _write(tmp_path, _docs()[:2]), "--baseline", KB_BASE]) == 1
    assert "30 days" not in capsys.readouterr().out


def test_cli_kb_check_reports_malformed_json(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"doc_id": "a", "text": \n')
    assert main(["kb-check", "--kb", str(bad), "--baseline", KB_BASE]) == 1
    assert "kb_unreadable" in capsys.readouterr().out
