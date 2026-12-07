"""Scrape raw data. Usage:

    python scripts/scrape.py turnbackhoax --max-pages 40
    python scripts/scrape.py mainstream --limit 300
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

# Jalankan langsung (python scripts/scrape.py) -> taruh root repo di sys.path agar `import hoaks` jalan.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import RAW_DIR
from hoaks.scraping import mainstream, turnbackhoax


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["turnbackhoax", "mainstream"])
    ap.add_argument("--max-pages", type=int, default=40)
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    if args.target == "turnbackhoax":
        rows = turnbackhoax.scrape(max_pages=args.max_pages)
    else:
        rows = mainstream.scrape(limit=args.limit)

    out = RAW_DIR / f"{args.target}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
