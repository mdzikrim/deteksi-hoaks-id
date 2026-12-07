"""Build the FAISS retrieval index from the hoax half of the dataset.

    python scripts/build_index.py

Only hoaks-labelled rows go into the index — stage 1 answers "is this a claim
Mafindo already debunked?".
"""
from __future__ import annotations

import pandas as pd

# Jalankan langsung (python scripts/build_index.py) -> taruh root repo di sys.path.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import LABEL_HOAKS, MODELS_DIR, PROCESSED_DIR
from hoaks.models.retrieval import FactCheckIndex


def main() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    hoax = df[df["label"] == LABEL_HOAKS]
    records = hoax[["text", "title", "url"]].to_dict("records")

    index = FactCheckIndex()
    index.build(records)
    out = MODELS_DIR / "factcheck_index"
    index.save(out)
    print(f"Indexed {len(records)} fact-checks -> {out}")


if __name__ == "__main__":
    main()
