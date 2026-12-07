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


def clean_text(text: str) -> str:
    """Minimal cleaning shared by all models: strip URLs and collapse spaces."""
    if not isinstance(text, str):
        return ""
    text = _URL.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def _fingerprint(text: str) -> str:
    norm = _WHITESPACE.sub(" ", text.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def deduplicate(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Drop exact/near-exact duplicates so the same article can't leak across
    train and test splits. Returns a new frame."""
    fp = df[text_col].map(_fingerprint)
    return df.loc[~fp.duplicated()].reset_index(drop=True)
