"""Run the checks, build a report, and decide the CI exit code."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from . import checks
from .checks import Finding, Severity
from .profiler import TableProfile


@dataclass
class CheckConfig:
    max_row_drop: float = 0.20
    max_null_increase: float = 0.10
    unique_key: Optional[str] = None
    freshness_minutes: Optional[int] = None


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(f.severity is Severity.FAIL for f in self.findings)

    def render(self) -> str:
        if not self.findings:
            return "Veloryn: all checks passed."
        lines = [str(f) for f in self.findings]
        status = "FAILED" if self.failed else "passed with warnings"
        return "\n".join(lines) + f"\n\nVeloryn: {status}."


def run_checks(baseline: TableProfile, current: TableProfile, cfg: CheckConfig) -> Report:
    findings: List[Finding] = []
    findings += checks.check_row_count_drop(baseline, current, cfg.max_row_drop)
    findings += checks.check_null_spike(baseline, current, cfg.max_null_increase)
    findings += checks.check_schema_drift(baseline, current)
    if cfg.unique_key:
        findings += checks.check_uniqueness(current, cfg.unique_key)
    if cfg.freshness_minutes is not None:
        findings += checks.check_freshness(current, cfg.freshness_minutes)
    return Report(findings=findings)
