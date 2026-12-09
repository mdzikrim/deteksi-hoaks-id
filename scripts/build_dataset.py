"""Merge every raw input into one clean, deduped dataset.

    python scripts/build_dataset.py

Reads whatever sits in data/raw/: the scrapers' .jsonl files and any .parquet
dropped there, such as the Kaggle jumpstart export. Everything in raw/ is an
input; data/processed/ holds only what this script produces, so a Kaggle export
left in processed/ would be silently discarded on the next build.

Keep `source` honest per row. It is the only thing separating the Kaggle
archive rows from the media outlets, and cross_source_split needs that
distinction to hold out an outlet.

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
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _load_raw() -> pd.DataFrame:
    """Every .jsonl and .parquet in data/raw/, concatenated."""
    frames: list[pd.DataFrame] = []
    for path in sorted(RAW_DIR.glob("*.jsonl")) + sorted(RAW_DIR.glob("*.parquet")):
        frame = (
            pd.DataFrame(_load_jsonl(path))
            if path.suffix == ".jsonl"
            else pd.read_parquet(path)
        )
        if frame.empty:
            print(f"[skip] {path.name}: kosong")
            continue
        print(f"[load] {path.name}: {len(frame)} baris")
        frames.append(frame)
    if not frames:
        raise SystemExit("No raw data found. Run scripts/scrape.py first.")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    df = _load_raw()
    before = len(df)

    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.split().str.len() >= 5]  # drop near-empty
    after_short = len(df)
    df = deduplicate(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset missing required columns: {missing}")

    out = PROCESSED_DIR / "dataset.parquet"
    df[REQUIRED_COLUMNS + ["title"]].to_parquet(out, index=False)

    print(f"\nDibuang: {before - after_short} baris terlalu pendek, "
          f"{after_short - len(df)} duplikat.")
    print(f"Dataset: {len(df)} baris, {df['label'].mean():.1%} hoaks -> {out}")

    # Composition matters more than the total here: the splits depend on it.
    print("\nper sumber (hoaks/valid):")
    pivot = df.pivot_table(index="source", columns="label", aggfunc="size", fill_value=0)
    for source, row in pivot.iterrows():
        print(f"  {source:24s} hoaks={row.get(1, 0):5d}  valid={row.get(0, 0):5d}")

    dates = pd.to_datetime(df["published_date"], errors="coerce")
    print(f"\ntanggal: {dates.notna().sum()}/{len(df)} terbaca, "
          f"{dates.min().date()} -> {dates.max().date()}")
    print("per tahun:")
    print(dates.dt.year.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
