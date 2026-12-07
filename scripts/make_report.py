"""Merge all reports/metrics_*.csv into one Markdown table for the README.

    python scripts/make_report.py
"""
from __future__ import annotations

import glob

import pandas as pd

# Jalankan langsung (python scripts/make_report.py) -> taruh root repo di sys.path.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import REPORTS_DIR

COLS = ["model", "scenario", "accuracy", "f1_macro", "recall_hoaks", "precision_hoaks", "n"]


def main() -> None:
    files = glob.glob(str(REPORTS_DIR / "metrics_*.csv"))
    if not files:
        raise SystemExit("No metrics_*.csv found. Train a model first.")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[[c for c in COLS if c in df.columns]].round(4)
    df = df.sort_values(["model", "scenario"])

    out = REPORTS_DIR / "summary.md"
    out.write_text("# Ringkasan metrik\n\n" + df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
