"""Delete finished runs older than N days from the Postgres store.

    python jobs/retention.py --days 30

Steps, edges and alerts of a deleted run go with it. Runs still going are never touched.
The database address comes from --dsn or $CASCADEGUARD_PG_DSN.
"""

from __future__ import annotations

import argparse
import os

import psycopg


def purge_older_than(days: int, dsn: str) -> int:
    """Returns the number of runs deleted."""
    with psycopg.connect(dsn) as conn:
        cur = conn.execute(
            "DELETE FROM pipeline_runs WHERE completed_at < now() - make_interval(days => %s)",
            [days],
        )
        return cur.rowcount


def main() -> int:
    parser = argparse.ArgumentParser(description="Delete runs older than N days.")
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--dsn", default=os.environ.get("CASCADEGUARD_PG_DSN"))
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be at least 1")
    if not args.dsn:
        parser.error("pass --dsn or set CASCADEGUARD_PG_DSN")
    print(f"deleted {purge_older_than(args.days, args.dsn)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
