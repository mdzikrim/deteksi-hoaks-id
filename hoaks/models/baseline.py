"""TF-IDF + Logistic Regression baseline.

This is a mandatory comparison point, not a throwaway. If IndoBERT only beats
this cheap model by 1-2 points, that is itself an interesting finding worth
discussing. Trains in seconds on CPU.
"""
from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hoaks.config import SEED


def build_model() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )


def train(texts, labels) -> Pipeline:
    model = build_model()
    model.fit(texts, labels)
    return model


def predict_proba(model: Pipeline, texts) -> list[float]:
    """Probability of the hoaks class (column 1)."""
    return model.predict_proba(texts)[:, 1].tolist()


def save(model: Pipeline, path: str | Path) -> None:
    joblib.dump(model, path)


def load(path: str | Path) -> Pipeline:
    return joblib.load(path)
