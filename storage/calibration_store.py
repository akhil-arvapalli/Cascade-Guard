"""Saves the alarm line to a small JSON file and reloads it at start-up.

The file also records which scoring setup produced it. Risk values from different models
are not comparable, so a calibration made with another setup is ignored, with a warning.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from core.detection.detector import Calibration

log = logging.getLogger("cascadeguard")


def scoring_fingerprint(config: dict[str, Any]) -> dict[str, Any]:
    """The settings that change what a CHRS value means."""
    scoring = config.get("scoring", {})
    nli = scoring.get("tier") == "nli"
    emb = config.get("embeddings", {})
    return {
        "tier": scoring.get("tier"),
        "attention": bool(scoring.get("use_attention_alpha", False)),
        "model": (
            config.get("models", {}).get("nli") if nli else emb.get("model", emb.get("backend"))
        ),
        "second_look": (
            [scoring.get("second_look_gate"), scoring.get("second_look_samples")]
            if config.get("models", {}).get("load_llm", False)
            else None
        ),
        "entropy": (
            config.get("risk_combiner", {}).get("lambda")
            if config.get("semantic_entropy", {}).get("enabled", False)
            else None
        ),
    }


class CalibrationStore:
    def __init__(self, path: str | Path, fingerprint: dict[str, Any]) -> None:
        self.path = Path(path)
        self.fingerprint = fingerprint

    def save(self, cal: Calibration) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"scoring": self.fingerprint, "saved_at": time.time(), **cal.to_dict()}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> Calibration | None:
        """None when the file is missing, unreadable, or made with another setup."""
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            cal = Calibration.from_dict(data)
        except (OSError, TypeError, ValueError) as exc:
            log.warning("ignoring unreadable calibration %s: %s", self.path, exc)
            return None
        if data.get("scoring") != self.fingerprint:
            log.warning("ignoring calibration %s: made with a different scoring setup", self.path)
            return None
        return cal
