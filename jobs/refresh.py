"""Recompute the monitor set S* of every pipeline template on a running server.

python jobs/refresh.py --base-url http://127.0.0.1:8000
python jobs/refresh.py --base-url http://127.0.0.1:8000 --loop 86400   # daily
"""

from __future__ import annotations

import argparse
import time

import httpx


def refresh_once(base_url: str, timeout_s: float = 30.0) -> int:
    """Returns the number of templates that failed."""
    failures = 0
    with httpx.Client(base_url=base_url, timeout=timeout_s) as client:
        templates: list[str] = client.get("/v1/placement/templates").json()["templates"]
        for template_id in templates:
            res = client.post("/v1/placement/refresh", json={"template_id": template_id})
            if res.status_code != 200:
                failures += 1
                print(f"FAIL {template_id}: HTTP {res.status_code} {res.text[:200]}")
                continue
            body = res.json()
            print(f"{template_id}: monitors={body['monitors']} from {body['history_runs']} runs")
        if not templates:
            print("no templates yet; nothing to refresh")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh monitor placement.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--loop", type=int, default=0, help="rerun every N seconds (0 = once)")
    args = parser.parse_args()
    if args.loop <= 0:
        return 1 if refresh_once(args.base_url) else 0
    while True:
        try:
            refresh_once(args.base_url)
        except httpx.HTTPError as exc:
            print(f"refresh failed ({exc}); retrying next cycle")
        time.sleep(args.loop)


if __name__ == "__main__":
    raise SystemExit(main())
