"""Run one model across all four evaluation scenarios and emit a report.

This is what turns raw metrics into the comparison table that headlines the
README and the thesis: random vs temporal vs cross-source vs short-text.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from hoaks.config import MAINSTREAM_SOURCES, REPORTS_DIR
from hoaks.data import splits
from hoaks.eval.metrics import compute_metrics

# A "trainer_fn" takes (train_df, val_df) and returns a "predict_fn": text-list -> P(hoaks) list.
TrainerFn = Callable[[pd.DataFrame, pd.DataFrame], Callable[[list[str]], list[float]]]


def _evaluate(test_df: pd.DataFrame, predict_fn, threshold: float = 0.5) -> dict:
    scores = predict_fn(test_df["text"].tolist())
    preds = [1 if s >= threshold else 0 for s in scores]
    return compute_metrics(test_df["label"].tolist(), preds, scores)


def run_all(df: pd.DataFrame, trainer_fn: TrainerFn, model_name: str) -> pd.DataFrame:
    """Train + evaluate the model under every applicable split; return a table.

    Scenarios that don't fit the data are skipped (not crashed): temporal needs
    dates, cross_source needs >=2 sources. On jumpstart data (single source) only
    random + temporal run — that's expected.
    """
    rows: list[dict] = []

    def _run(name: str, split_tuple: tuple) -> None:
        train_df, val_df, test_df = split_tuple
        if len(test_df) == 0:
            print(f"[harness] lewati {name}: test set kosong.")
            return
        predict_fn = trainer_fn(train_df, val_df)
        m = _evaluate(test_df, predict_fn)
        m.update({"model": model_name, "scenario": name})
        rows.append(m)
        short = splits.short_text_view(test_df)  # bonus: stress test teks pendek
        if len(short) >= 20:
            ms = _evaluate(short, predict_fn)
            ms.update({"model": model_name, "scenario": f"{name}_short_text"})
            rows.append(ms)

    # 1) random — selalu bisa
    _run("random", splits.random_split(df))

    # 2) temporal — butuh tanggal yang bisa diparse
    try:
        _run("temporal", splits.temporal_split(df))
    except Exception as exc:
        print(f"[harness] lewati temporal: {exc}")

    # 3) cross_source — butuh >=2 sumber
    source_set = set(df["source"])
    if len(source_set) >= 2:
        holdout = next((s for s in MAINSTREAM_SOURCES if s in source_set), None)
        holdout = holdout or df["source"].value_counts().idxmin()
        try:
            _run("cross_source", splits.cross_source_split(df, holdout))
        except Exception as exc:
            print(f"[harness] lewati cross_source: {exc}")
    else:
        print(f"[harness] lewati cross_source: hanya 1 sumber (butuh >=2).")

    table = pd.DataFrame(rows)
    out = Path(REPORTS_DIR) / f"metrics_{model_name}.csv"
    table.to_csv(out, index=False)
    print(f"[harness] wrote {out}")
    return table
