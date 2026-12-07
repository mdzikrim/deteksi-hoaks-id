"""Merge raw scrapes + optional Kaggle CSV into one clean, deduped dataset.

    python scripts/build_dataset.py

Output: data/processed/dataset.parquet with the columns in config.REQUIRED_COLUMNS.
"""
from __future__ import annotations

import json

import pandas as pd

# Jalankan langsung (python scripts/build_dataset.py) -> taruh root repo di sys.path.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import PROCESSED_DIR, RAW_DIR, REQUIRED_COLUMNS
from hoaks.data.preprocess import clean_text, deduplicate


def _load_jsonl(path):
    if not path.exists():
        print(f"[skip] {path} not found")
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    rows = _load_jsonl(RAW_DIR / "turnbackhoax.jsonl") + _load_jsonl(RAW_DIR / "mainstream.jsonl")
    if not rows:
        raise SystemExit("No raw data found. Run scripts/scrape.py first.")

    df = pd.DataFrame(rows)
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.split().str.len() >= 5]  # drop near-empty
    df = deduplicate(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset missing required columns: {missing}")

    out = PROCESSED_DIR / "dataset.parquet"
    df[REQUIRED_COLUMNS + ["title"]].to_parquet(out, index=False)
    print(f"Built dataset: {len(df)} rows, {df['label'].mean():.1%} hoaks -> {out}")


if __name__ == "__main__":
    main()
