"""Train + evaluate the TF-IDF baseline across all splits.

    python scripts/train_baseline.py
"""
from __future__ import annotations

import pandas as pd

# Jalankan langsung (python scripts/train_baseline.py) -> taruh root repo di sys.path.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import PROCESSED_DIR
from hoaks.eval.harness import run_all
from hoaks.models import baseline


def trainer_fn(train_df, val_df):
    model = baseline.train(train_df["text"], train_df["label"])
    return lambda texts: baseline.predict_proba(model, texts)


def main() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    table = run_all(df, trainer_fn, model_name="tfidf_logreg")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
