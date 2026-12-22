"""Gate releases on RAG evaluation scores, the same way tables are gated on profiles."""

from __future__ import annotations

import json
from dataclasses import asdict

from velorynai.evaluation import EvalResult

from .checks import Finding, Severity
from .engine import Report

METRICS = ("retrieval_hit_rate", "faithfulness", "answer_relevance")


def save_eval_baseline(result: EvalResult, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(asdict(result), fh, indent=2)
        fh.write("\n")


def load_eval_baseline(path: str) -> EvalResult:
    with open(path) as fh:
        return EvalResult(**json.load(fh))


def check_eval(baseline: EvalResult, current: EvalResult, max_drop: float = 0.05) -> Report:
    """Fail if any metric falls by more than max_drop (absolute) vs. baseline."""
    findings = []
    for field in ("n", "k", "rerank"):
        old, new = getattr(baseline, field), getattr(current, field)
        if old != new:
            findings.append(Finding("eval_config", Severity.WARN, field, f"differs from baseline ({old} -> {new})"))
    for metric in METRICS:
        old, new = getattr(baseline, metric), getattr(current, metric)
        if old - new > max_drop + 1e-9:
            findings.append(Finding(
                "eval_regression", Severity.FAIL, metric,
                f"fell {old - new:.2f} ({old:.2f} -> {new:.2f}), limit {max_drop:.2f}",
            ))
    return Report(findings=findings)
