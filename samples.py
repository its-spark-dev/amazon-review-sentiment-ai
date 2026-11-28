"""The "Try a sample" reviews and their precomputed outcomes.

The samples are the same for everyone, so their outcomes for the release models
are computed once (``scripts/build_sample_outcomes.py``) and committed as
``models/sample_outcomes.json``. Each model's entry is keyed by the SHA-256 of
its artifact and each outcome by the exact sample text, so a retrained or
replaced model, or an edited sample, simply finds no entry and the app falls
back to predicting as usual. A wrong cached result is never served.
"""

import json
import logging
from pathlib import Path
import re

from inference import MODELS_DIR, file_sha256
from prefetch import evaluate

SAMPLE_REVIEWS = {
    "Positive": "These cookies are fantastic. Fresh, crunchy, and my kids love them. Will buy again!",
    "Neutral": "The coffee is okay. Not as bold as I hoped, but it's drinkable and the price is fair.",
    "Negative": "Arrived stale and the bag was torn open. Tasted awful, complete waste of money.",
}
SAMPLE_OUTCOMES = MODELS_DIR / "sample_outcomes.json"
KEY_PATTERN = re.compile(r"[a-z_]+")  # the watcher accepts only these keys in a CSS selector

logger = logging.getLogger(__name__)


def button_key(name: str) -> str:
    """Widget key of a sample's button; the browser finds it by the ``st-key-<key>`` class."""
    return f"sample_{name.lower()}"


def build(model_paths, load) -> dict:
    """Outcomes of every sample on every model: ``{"models": {sha256: {"name", "outcomes"}}}``."""
    models = {}
    for path in sorted(Path(p) for p in model_paths):
        model = load(path)
        outcomes = {text: evaluate(model, text) for text in SAMPLE_REVIEWS.values()}
        models[file_sha256(path)] = {"name": path.name, "outcomes": outcomes}
    return {"models": models}


def load_table(path: Path = SAMPLE_OUTCOMES) -> dict:
    """``{sha256: {sample text: outcome}}`` from ``path``; empty when it is missing or malformed."""
    try:
        with open(path, encoding="utf-8") as fh:
            models = json.load(fh)["models"]
        table = {}
        for digest, entry in models.items():
            outcomes = entry["outcomes"]
            if not isinstance(digest, str) or not isinstance(outcomes, dict):
                raise ValueError(f"bad entry for {digest!r}")
            table[digest] = {t: o for t, o in outcomes.items() if _is_outcome(o)}
        return table
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("Ignoring sample outcomes in %s: %s", path, exc)
        return {}


def _is_outcome(outcome) -> bool:
    if not isinstance(outcome, dict):
        return False
    if "warning" in outcome:
        return isinstance(outcome["warning"], str)
    view = outcome.get("view")
    return isinstance(view, dict) and isinstance(view.get("label"), str)


def lookup(table: dict, path: Path, text: str) -> dict | None:
    """The precomputed outcome of sample ``text`` on the model at ``path``, if one exists."""
    if text not in SAMPLE_REVIEWS.values() or not table:
        return None  # typed text never pays for hashing the model file
    try:
        return table.get(file_sha256(path), {}).get(text)
    except OSError:
        return None
