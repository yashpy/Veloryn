"""Profile a table into a compact, comparable summary.

The profile is intentionally small (schema + a handful of per-column stats) so it is cheap
to compute on every pipeline run and cheap to diff against a baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ColumnProfile:
    name: str
    type: str
    null_fraction: float
    distinct_fraction: float
    min: Optional[str] = None
    max: Optional[str] = None


@dataclass
class TableProfile:
    table: str
    row_count: int
    columns: Dict[str, ColumnProfile] = field(default_factory=dict)
    max_timestamp: Optional[str] = None  # for freshness checks

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table": self.table,
            "row_count": self.row_count,
            "max_timestamp": self.max_timestamp,
            "columns": {k: asdict(v) for k, v in self.columns.items()},
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "TableProfile":
        cols = {k: ColumnProfile(**v) for k, v in d.get("columns", {}).items()}
        return TableProfile(
            table=d["table"],
            row_count=d["row_count"],
            max_timestamp=d.get("max_timestamp"),
            columns=cols,
        )


def profile_table(con, table: str, timestamp_col: Optional[str] = None) -> TableProfile:
    """Profile a table via a DBAPI connection (DuckDB / Snowflake / Postgres compatible)."""
    row_count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    schema = con.execute(f"DESCRIBE {table}").fetchall()
    columns: Dict[str, ColumnProfile] = {}
    for row in schema:
        col_name, col_type = row[0], str(row[1])
        if row_count == 0:
            columns[col_name] = ColumnProfile(col_name, col_type, 0.0, 0.0)
            continue
        nulls, distinct, cmin, cmax = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN "{col_name}" IS NULL THEN 1 ELSE 0 END) * 1.0 / COUNT(*),
                COUNT(DISTINCT "{col_name}") * 1.0 / COUNT(*),
                CAST(MIN("{col_name}") AS VARCHAR),
                CAST(MAX("{col_name}") AS VARCHAR)
            FROM {table}
            """
        ).fetchone()
        columns[col_name] = ColumnProfile(
            name=col_name,
            type=col_type,
            null_fraction=float(nulls or 0.0),
            distinct_fraction=float(distinct or 0.0),
            min=cmin,
            max=cmax,
        )

    max_ts = None
    if timestamp_col:
        max_ts = con.execute(
            f'SELECT CAST(MAX("{timestamp_col}") AS VARCHAR) FROM {table}'
        ).fetchone()[0]

    return TableProfile(table=table, row_count=row_count, columns=columns, max_timestamp=max_ts)
