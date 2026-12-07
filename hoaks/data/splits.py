"""Train/test splitting strategies.

This module is the scientific heart of the project. Beyond the usual random
split it implements two splits that most prior work skips, which is where this
project's contribution comes from:

* temporal   -> train on older news, test on newer news (concept drift)
* cross_source -> hold out one media source entirely (detects style leakage)

All functions take a DataFrame with the columns declared in config.REQUIRED_COLUMNS
and return (train_df, val_df, test_df).
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from hoaks.config import SEED


def random_split(
    df: pd.DataFrame, test_size: float = 0.1, val_size: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified random split — the apples-to-apples baseline vs prior work."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=SEED
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["label"], random_state=SEED
    )
    return _reset(train), _reset(val), _reset(test)


def temporal_split(
    df: pd.DataFrame, train_frac: float = 0.8, val_frac: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time: oldest news -> train, newest -> test (chronological).

    Simulates the real task: classify hoaxes about topics the model never saw
    during training. Expect metrics to drop vs random_split — that drop is a
    finding, not a bug. Rows without a parseable date are dropped with a note.
    Splits on fractions of the sorted timeline, so it adapts to any date range
    (works whether the data spans 2015-2020 or is freshly scraped).
    """
    dates = pd.to_datetime(df["published_date"], errors="coerce")
    ok = dates.notna()
    if not ok.all():
        print(f"[temporal_split] {int((~ok).sum())} baris tanpa tanggal valid dibuang.")
        df, dates = df[ok], dates[ok]
    if len(df) < 10:
        raise ValueError("terlalu sedikit baris bertanggal untuk temporal split.")
    order = dates.sort_values(kind="mergesort").index  # stabil, tertua dulu
    n = len(order)
    i_train, i_val = int(n * train_frac), int(n * (train_frac + val_frac))
    train = df.loc[order[:i_train]]
    val = df.loc[order[i_train:i_val]]
    test = df.loc[order[i_val:]]
    return _reset(train), _reset(val), _reset(test)


def cross_source_split(
    df: pd.DataFrame, holdout_source: str, val_size: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hold out one source entirely for the test set.

    If accuracy collapses here, the model likely learned to recognise a media
    outlet's writing style rather than deception — the single most important
    failure mode to check for in this task.

    CAVEAT (label-source confound): if hoaks come from a single source
    (TurnBackHoax) and valid news from the outlets, holding out one mainstream
    outlet makes the test set single-class (all valid). Then this measures
    *specificity* on an unseen outlet (does the model over-flag unfamiliar real
    news as hoax?) — read `accuracy`, not `recall_hoaks`. A two-class
    cross-source test needs hoaks from multiple fact-check sources; see the
    Colab notebook's "data caveats" note.
    """
    if holdout_source not in set(df["source"]):
        raise ValueError(f"'{holdout_source}' not found in df['source'].")
    test = df[df["source"] == holdout_source]
    remaining = df[df["source"] != holdout_source]
    train, val = train_test_split(
        remaining, test_size=val_size, stratify=remaining["label"], random_state=SEED
    )
    return _reset(train), _reset(val), _reset(test)


def short_text_view(df: pd.DataFrame, max_words: int = 25) -> pd.DataFrame:
    """Return only short samples (title/caption length) to stress-test the model
    on the format hoaxes actually spread in on social media."""
    return _reset(df[df["text"].str.split().str.len() <= max_words])


def _reset(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.reset_index(drop=True)
