"""Central configuration: paths, labels, and model defaults.

Every module imports paths/constants from here so nothing is hardcoded twice.
Environment overrides are read from a .env file if python-dotenv is installed.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Labels --------------------------------------------------------------
# Binary task. 1 = hoaks, 0 = valid. Keep this mapping fixed everywhere.
LABEL_HOAKS = 1
LABEL_VALID = 0
LABEL_NAMES = {LABEL_VALID: "valid", LABEL_HOAKS: "hoaks"}

# Columns every processed sample must carry. `source` and `published_date`
# are what make the temporal and cross-source evaluation splits possible.
REQUIRED_COLUMNS = ["text", "label", "source", "published_date", "url"]

# --- Models --------------------------------------------------------------
INDOBERT_MODEL = os.getenv("INDOBERT_MODEL", "indobenchmark/indobert-base-p2")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "firqaaa/indo-sentence-bert-base")
MAX_LENGTH = 256
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.75"))

# Sources treated as "mainstream / valid". Used by the cross-source split to
# hold one out entirely. Keep names consistent with the scrapers.
MAINSTREAM_SOURCES = ["cnn", "kompas", "detik", "tempo"]
HOAX_SOURCE = "turnbackhoax"

SEED = 42
