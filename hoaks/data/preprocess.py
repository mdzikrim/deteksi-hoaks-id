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

# Outlet datelines, the mirror image of the problem above. Every newsroom
# stamps its own: "Jakarta, CNN Indonesia --", "Jakarta (ANTARA) -",
# "Palembang -\n". They appear only in valid rows, so they leak the label, and
# because each outlet's format differs they also leak the source, which is what
# cross_source_split exists to detect. Patterns are deliberately narrow:
# each one needs an outlet name or a trailing newline, so ordinary prose that
# happens to contain a dash survives.
_DATELINES = (
    re.compile(r"^[^\n,]{1,30},\s*CNN\s+Indonesia\s*[-–—]{1,2}\s*", re.I),
    re.compile(r"^[^\n(]{1,30}\(\s*ANTARA[^)]{0,12}\)\s*[-–—]{1,2}\s*", re.I),
    re.compile(r"^[A-Z][A-Za-z.\s]{1,25}\s[-–—]\s*\n"),
)

# Outlet names anywhere in the body, not just the dateline: "dikonfirmasi CNN
# Indonesia" leaks the label exactly as the dateline does. Mirrors the
# _FACTCHECKER removal on the hoax side.
#
# Case matters here. "antara" is an ordinary Indonesian word meaning "between",
# so only the parenthesised or all-caps forms may be stripped; a case-
# insensitive pattern would gut the text.
_OUTLETS = re.compile(
    r"CNN\s+Indonesia|detik\.?com|Kompas\.com|Tempo\.co|Liputan6|Republika(?:\.co\.id)?",
    re.I,
)
_OUTLETS_CASED = re.compile(r"\(\s*ANTARA[^)]{0,12}\)|\bANTARA\b")


def clean_text(text: str) -> str:
    """Minimal cleaning shared by all models.

    Strips URLs, fact-checker boilerplate and archive tags, then collapses
    whitespace. The boilerplate removal is not cosmetic: see _FACTCHECKER.
    """
    if not isinstance(text, str):
        return ""
    # Datelines go first: one pattern keys off the newline that follows them,
    # so stripping them has to happen before whitespace is collapsed.
    for pattern in _DATELINES:
        text = pattern.sub("", text, count=1)
    text = _URL.sub(" ", text)
    text = _ARCHIVE_TAG.sub(" ", text)
    text = _FACTCHECKER.sub(" ", text)
    text = _OUTLETS.sub(" ", text)
    text = _OUTLETS_CASED.sub(" ", text)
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
