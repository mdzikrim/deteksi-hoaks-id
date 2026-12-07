"""LIME word-importance explanations for a prediction.

Surfaces which words pushed a text toward "hoaks" — the UI highlights these.
LIME on CPU takes ~5-20s per text, so the API exposes this as an opt-in
"explain this result" action with a spinner, never on every request.
"""
from __future__ import annotations

from typing import Callable

LABELS = ["valid", "hoaks"]


def explain(text: str, proba_fn: Callable[[list[str]], "list[list[float]]"], num_features: int = 10):
    """proba_fn: batch -> array of [P(valid), P(hoaks)] rows (LIME's contract).

    Returns a list of (word, weight) pairs; positive weight = pushed toward hoaks.
    """
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=LABELS)
    exp = explainer.explain_instance(
        text, proba_fn, num_features=num_features, labels=(1,)
    )
    return [{"token": tok, "weight": float(w)} for tok, w in exp.as_list(label=1)]
