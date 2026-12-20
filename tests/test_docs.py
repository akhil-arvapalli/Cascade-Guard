"""The guide promises to cover every file and function. This keeps the promise."""

import ast
import re
from pathlib import Path

GUIDE = Path("docs/PROJECT_GUIDE.md").read_text(encoding="utf-8")
PACKAGES = ("core", "agent", "api", "sdk", "storage", "eval", "scripts", "jobs")


def test_guide_covers_every_file_and_function():
    missing = []
    for path in (p for d in PACKAGES for p in Path(d).rglob("*.py") if p.name != "__init__.py"):
        names = [path.name]
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != "main":
                names.append(node.name)
        missing += [f"{path.as_posix()}: {n}" for n in names if n not in GUIDE]
    assert missing == []


def test_links_between_documents_work():
    broken = []
    for doc in [*Path(".").glob("*.md"), *Path("docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)", doc.read_text(encoding="utf-8")):
            if not link.startswith("http") and not (doc.parent / link).exists():
                broken.append(f"{doc}: {link}")
    assert broken == []
