"""End-to-end demo: capture a baseline on healthy data, then catch a regression.

Builds an in-memory DuckDB warehouse, profiles a healthy `orders` table as the baseline,
then mutates the table to introduce real regressions (volume drop, null spike, schema
drift) and shows Veloryn blocking it.
"""

from __future__ import annotations

import duckdb

from veloryn.engine import CheckConfig, run_checks
from veloryn.profiler import profile_table


def _build_healthy(con):
    con.execute(
        """
        CREATE TABLE orders AS
        SELECT
            i                           AS order_id,
            (i % 500)                   AS customer_id,
            round(random() * 100, 2)    AS total_amount,
            'paid'                      AS status
        FROM range(10000) t(i)
        """
    )


def _introduce_regression(con):
    # 1) volume drop (keep only 50%), 2) null spike in total_amount, 3) schema drift (drop status)
    con.execute("CREATE OR REPLACE TABLE orders AS SELECT * FROM orders WHERE order_id % 2 = 0")
    con.execute("UPDATE orders SET total_amount = NULL WHERE order_id % 4 = 0")
    con.execute("ALTER TABLE orders DROP COLUMN status")


def main() -> int:
    con = duckdb.connect(":memory:")
    _build_healthy(con)

    baseline = profile_table(con, "orders")
    cfg = CheckConfig(max_row_drop=0.20, max_null_increase=0.10, unique_key="order_id")

    print("=== Healthy run (expect pass) ===")
    healthy = run_checks(baseline, profile_table(con, "orders"), cfg)
    print(healthy.render())
    assert not healthy.failed

    print("\n=== Regressed run (expect FAIL + blocked) ===")
    _introduce_regression(con)
    regressed = run_checks(baseline, profile_table(con, "orders"), cfg)
    print(regressed.render())
    assert regressed.failed

    print("\nDemo OK: Veloryn passed healthy data and blocked the regression.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
