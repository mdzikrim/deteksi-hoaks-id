"""Evaluation metrics shared by every model, so numbers are always comparable.

On imbalanced data accuracy lies — macro-F1 and per-class recall are the honest
headline numbers. Always report the confusion matrix alongside them.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from hoaks.config import LABEL_HOAKS


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
) -> dict:
    """Return a flat dict of metrics for one evaluation run.

    y_score (probability of the hoaks class) is optional; when given we also
    report ROC-AUC. Recall on the hoaks class is surfaced explicitly because a
    hoax slipping through is the costliest error.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_hoaks": float(prec[LABEL_HOAKS]),
        "recall_hoaks": float(rec[LABEL_HOAKS]),
        "f1_hoaks": float(f1[LABEL_HOAKS]),
        "n": int(len(y_true)),
    }
    if y_score is not None and len(set(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> np.ndarray:
    """Rows = true, cols = predicted, order [valid, hoaks]."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])
