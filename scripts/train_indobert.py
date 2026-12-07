"""Fine-tune IndoBERT and evaluate across all splits. Run on Colab/Kaggle GPU.

    python scripts/train_indobert.py --focal-loss

Note: retraining a transformer for every split is slow. For the full 4-scenario
table run this on GPU; for a quick check use --random-only.
"""
from __future__ import annotations

import argparse

import pandas as pd

# Jalankan langsung (python scripts/train_indobert.py) -> taruh root repo di sys.path.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import PROCESSED_DIR
from hoaks.data import splits
from hoaks.eval.harness import run_all
from hoaks.eval.metrics import compute_metrics
from hoaks.models.indobert import IndoBertClassifier, TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--focal-loss", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--random-only", action="store_true", help="quick single-split run")
    args = ap.parse_args()

    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    cfg = TrainConfig(epochs=args.epochs, use_focal_loss=args.focal_loss)

    def trainer_fn(train_df, val_df):
        model_dir = train(train_df, val_df, cfg)
        clf = IndoBertClassifier(model_dir)
        return lambda texts: [clf.predict_proba(t) for t in texts]

    tag = "indobert_focal" if args.focal_loss else "indobert"

    if args.random_only:
        tr, va, te = splits.random_split(df)
        predict_fn = trainer_fn(tr, va)
        scores = predict_fn(te["text"].tolist())
        preds = [1 if s >= 0.5 else 0 for s in scores]
        print(compute_metrics(te["label"].tolist(), preds, scores))
    else:
        table = run_all(df, trainer_fn, model_name=tag)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
