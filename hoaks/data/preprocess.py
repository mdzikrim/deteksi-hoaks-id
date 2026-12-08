"""Text cleaning and deduplication.

Keep this deliberately light: IndoBERT wants natural text, so we do NOT
stem/stopword-strip for the transformer path. Heavy normalisation is only
applied inside the TF-IDF baseline (see models/baseline.py).
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

_WHITESPACE = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+")

# Fact-checker boilerplate. Mafindo narrates provenance inside the Narasi block
# ("Tim Pemeriksa Fakta Mafindo (TurnBackHoax) menemukan klaim serupa pada...")
# and tags its own archive snapshots with [ arsip ]. Both phrases occur only in
# hoax-labelled rows, never in mainstream news, so a classifier can use them as
# a shortcut and score well without reading the claim. That is the source-style
# leakage this project exists to measure, so strip it before it reaches a model.
_FACTCHECKER = re.compile(
    r"(?:dari\s+pengamatan\s+)?tim\s+pemeriksa\s+fakta\s+mafindo"
    r"(?:\s*\(\s*turn\s*back\s*hoax\s*\))?|mafindo|turn\s*back\s*hoax",
    re.I,
)
# Covers "[ arsip ]", "[arsip]", "( arsip cadangan )", "( Arsip Transkrip )".
_ARCHIVE_TAG = re.compile(r"[\[(]\s*arsip(?:\s+\w+)?\s*[\])]", re.I)


def clean_text(text: str) -> str:
    """Minimal cleaning shared by all models.

    Strips URLs, fact-checker boilerplate and archive tags, then collapses
    whitespace. The boilerplate removal is not cosmetic: see _FACTCHECKER.
    """
    if not isinstance(text, str):
        return ""
    text = _URL.sub(" ", text)
    text = _ARCHIVE_TAG.sub(" ", text)
    text = _FACTCHECKER.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    # Tidy punctuation left stranded by the removals above.
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text.strip()


def _fingerprint(text: str) -> str:
    norm = _WHITESPACE.sub(" ", text.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def deduplicate(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Drop exact/near-exact duplicates so the same article can't leak across
    train and test splits. Returns a new frame."""
    fp = df[text_col].map(_fingerprint)
    return df.loc[~fp.duplicated()].reset_index(drop=True)
