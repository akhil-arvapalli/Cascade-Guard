"""Open the demo in the browser once the server answers."""

from __future__ import annotations

import time
import urllib.request
import webbrowser

BASE = "http://127.0.0.1:8000"


def main() -> int:
    for _ in range(300):
        try:
            urllib.request.urlopen(f"{BASE}/health", timeout=2)
        except OSError:
            time.sleep(1)
            continue
        webbrowser.open(f"{BASE}/dashboard/")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
