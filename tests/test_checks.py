from datetime import datetime, timedelta, timezone

from veloryn import checks
from veloryn.checks import Severity
from veloryn.profiler import ColumnProfile, TableProfile


def _profile(rows, cols, max_ts=None):
    return TableProfile(table="t", row_count=rows, columns=cols, max_timestamp=max_ts)


def _col(name, type="INTEGER", null=0.0, distinct=1.0):
    return ColumnProfile(name=name, type=type, null_fraction=null, distinct_fraction=distinct)


def test_row_count_drop_fails_past_threshold():
    base = _profile(1000, {"id": _col("id")})
    cur = _profile(500, {"id": _col("id")})
    out = checks.check_row_count_drop(base, cur, max_drop=0.20)
    assert out and out[0].severity is Severity.FAIL


def test_row_count_small_drop_ok():
    base = _profile(1000, {"id": _col("id")})
    cur = _profile(950, {"id": _col("id")})
    assert checks.check_row_count_drop(base, cur, max_drop=0.20) == []


def test_null_spike_fails():
    base = _profile(1000, {"amt": _col("amt", null=0.0)})
    cur = _profile(1000, {"amt": _col("amt", null=0.30)})
    out = checks.check_null_spike(base, cur, max_increase=0.10)
    assert out and out[0].column == "amt" and out[0].severity is Severity.FAIL


def test_schema_drift_removed_column_fails():
    base = _profile(10, {"id": _col("id"), "status": _col("status", "VARCHAR")})
    cur = _profile(10, {"id": _col("id")})
    out = checks.check_schema_drift(base, cur)
    assert any(f.column == "status" and f.severity is Severity.FAIL for f in out)


def test_schema_drift_type_change_fails():
    base = _profile(10, {"amt": _col("amt", "INTEGER")})
    cur = _profile(10, {"amt": _col("amt", "VARCHAR")})
    out = checks.check_schema_drift(base, cur)
    assert any(f.severity is Severity.FAIL for f in out)


def test_schema_drift_new_column_warns_not_fails():
    base = _profile(10, {"id": _col("id")})
    cur = _profile(10, {"id": _col("id"), "extra": _col("extra")})
    out = checks.check_schema_drift(base, cur)
    assert all(f.severity is not Severity.FAIL for f in out)
    assert any(f.severity is Severity.WARN for f in out)


def test_uniqueness_fails_on_duplicates():
    cur = _profile(1000, {"id": _col("id", distinct=0.8)})
    out = checks.check_uniqueness(cur, "id")
    assert out and out[0].severity is Severity.FAIL


def test_freshness_fail_when_stale():
    old = (datetime.now(timezone.utc) - timedelta(minutes=120)).isoformat()
    cur = _profile(10, {"id": _col("id")}, max_ts=old)
    out = checks.check_freshness(cur, max_age_minutes=30)
    assert out and out[0].severity is Severity.FAIL


def test_freshness_ok_when_recent():
    recent = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
    cur = _profile(10, {"id": _col("id")}, max_ts=recent)
    assert checks.check_freshness(cur, max_age_minutes=30) == []
