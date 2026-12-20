"""Build both versions of the paper from the measured results.

    python -m scripts.build_paper

paper/conference.tex and paper/college.tex differ only in title and authors; the text is in
paper/body.tex and every number comes from eval/results/. Needs pdflatex, either installed
or in ../_local/tinytex.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from eval import paper_numbers

PAPER = Path("paper")
LOCAL = Path("../_local/tinytex/bin/windows/pdflatex.exe")
VERSIONS = {"conference": "CascadeGuard_Conference", "college": "CascadeGuard_College"}


def main() -> int:
    latex = shutil.which("pdflatex") or (str(LOCAL.resolve()) if LOCAL.is_file() else None)
    if latex is None:
        print("pdflatex not found; install TeX Live or MiKTeX, or upload paper/ to Overleaf")
        return 1
    paper_numbers.main()
    for source, name in VERSIONS.items():
        command = [latex, "-interaction=nonstopmode", "-halt-on-error", f"-jobname={name}", source]
        for _ in range(3):  # references settle on the third pass
            done = subprocess.run(command, cwd=PAPER, capture_output=True, text=True)
        log = (PAPER / f"{name}.log").read_text(encoding="latin-1")
        if done.returncode or "undefined" in log:
            print(f"{source}: see paper/{name}.log")
            return 1
        for ext in ("aux", "log", "out"):
            (PAPER / f"{name}.{ext}").unlink(missing_ok=True)
        print(f"wrote paper/{name}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
