import duckdb

from veloryn.engine import CheckConfig, run_checks
from veloryn.profiler import profile_table


def test_engine_passes_identical_profile():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE orders AS SELECT i AS order_id, i*1.0 AS amt FROM range(1000) t(i)")
    base = profile_table(con, "orders")
    report = run_checks(base, profile_table(con, "orders"), CheckConfig(unique_key="order_id"))
    assert not report.failed


def test_engine_blocks_on_regression():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE orders AS SELECT i AS order_id, i*1.0 AS amt FROM range(1000) t(i)")
    base = profile_table(con, "orders")
    con.execute("CREATE OR REPLACE TABLE orders AS SELECT * FROM orders WHERE order_id % 3 = 0")
    report = run_checks(base, profile_table(con, "orders"), CheckConfig())
    assert report.failed
