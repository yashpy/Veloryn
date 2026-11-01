# Veloryn

**A speed-first data-reliability platform that catches schema drift and data-quality
regressions in CI — *before* they reach the warehouse.**

Bad data doesn't announce itself. A column's null-rate quietly doubles, a distribution
shifts, a type changes, a freshness SLA slips — and the first time anyone notices is when a
dashboard is wrong or an ML feature silently degrades, hours or days later. Veloryn moves
detection to the moment data is produced: it **profiles** each table, **diffs** the profile
against the last known-good baseline, and **fails the pipeline** on a regression.

```
   table snapshot ──▶ profiler ──▶ profile (row count, null %, distinct %, min/max, schema)
                                        │
                          baseline ◀────┤ diff
                                        ▼
                                  check engine
                        (row-count drop, null spike, schema drift,
                         freshness breach, uniqueness violation)
                                        │
                        ┌───────────────┴───────────────┐
                        ▼                                ▼
                   exit 0 (healthy)              exit 1 (regression)
                  pipeline proceeds        pipeline blocked + report
```

## Why it matters

| Problem | Veloryn |
| --- | --- |
| Data incidents found hours later in BI/ML | Found in seconds, at the pipeline step |
| "Is this table OK to publish?" is a guess | A pass/fail gate with an explained report |
| Drift (nulls, volume, distribution) is invisible | Diffed against a baseline every run |

Veloryn is the data-engineering analogue of a test suite: fast, low-footprint, and run on
every change so regressions never silently ship.

## What's in here

| Path | What it is |
| --- | --- |
| `veloryn/profiler.py` | Profiles a table into a compact, comparable summary (schema + per-column stats). |
| `veloryn/checks.py` | The check library: row-count drop, null-rate spike, schema drift, freshness, uniqueness — each with a severity and a reason. |
| `veloryn/engine.py` | Runs the checks, produces a report, and sets the exit code (the CI gate). |
| `veloryn/baseline.py` | Save/load the known-good baseline profile (JSON). |
| `veloryn/cli.py` | `profile`, `baseline`, and `check` commands. |
| `examples/` | A demo warehouse (DuckDB) with a healthy run and a regressed run. |
| `tests/` | Unit tests over every check and the diff logic. |

## Install & run

```bash
pip install -e ".[dev]"

# 1. Capture a known-good baseline from a healthy table
veloryn baseline --db examples/demo.duckdb --table orders --out baseline.json

# 2. On every later run, check the table against it (this is the CI gate)
veloryn check --db examples/demo.duckdb --table orders --baseline baseline.json
```

Run the end-to-end demo (builds a DuckDB warehouse, shows a healthy pass then a regression
fail):

```bash
python -m examples.demo
```

## My contribution

I designed and built Veloryn end to end:

- **The profiler** — a single pass that summarizes a table into schema + per-column stats
  (null %, distinct %, min/max, row count) cheap enough to run on every pipeline step.
- **The check library** — each data-quality check (volume drop, null spike, schema drift,
  freshness breach, uniqueness) implemented as a pure function with a severity and a
  human-readable reason, so results are explainable in CI.
- **The engine + CI gate** — aggregates checks into a report and an exit code so a
  regression blocks the merge/publish, exactly like a failing test.
- **The baseline model** — versioned known-good profiles that make drift measurable.

## Results / evaluation

The test suite exercises every check against healthy and regressed fixtures, and
`examples/demo.py` reproduces a healthy pass and a blocked regression end to end. The repo
ships the methodology; real detection/latency numbers come from running it on your data.

## License

MIT
