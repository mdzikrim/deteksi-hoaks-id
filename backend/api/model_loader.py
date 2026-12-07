"""Lazy singleton loader for the inference pipeline.

Loads the FAISS index and IndoBERT model once, on first request. If artifacts
aren't present yet (e.g. before you've trained anything), it returns a pipeline
in DEGRADED mode so the API and frontend still run for development — the
response is clearly flagged as a stub, never silently faked.
"""
from __future__ import annotations

import sys
from pathlib import Path

# make the `hoaks` package importable from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_PIPELINE = None
_DEGRADED = False


def _try_load():
    from hoaks.config import MODELS_DIR
    from hoaks.pipeline.orchestrator import HoaxPipeline

    index = None
    classifier = None
    index_dir = Path(MODELS_DIR) / "factcheck_index"
    model_dir = Path(MODELS_DIR) / "indobert-hoaks"

    if index_dir.exists():
        from hoaks.models.retrieval import FactCheckIndex

        index = FactCheckIndex().load(index_dir)
    if model_dir.exists():
        from hoaks.models.indobert import IndoBertClassifier

        classifier = IndoBertClassifier(str(model_dir))

    if index is None and classifier is None:
        return None  # nothing trained yet
    return HoaxPipeline(index=index, classifier=classifier)


def get_pipeline():
    """Return (pipeline, degraded_flag). Cached after first call."""
    global _PIPELINE, _DEGRADED
    if _PIPELINE is not None or _DEGRADED:
        return _PIPELINE, _DEGRADED
    try:
        _PIPELINE = _try_load()
    except Exception as exc:  # missing torch, corrupt artifacts, etc.
        print(f"[model_loader] load failed, running degraded: {exc}")
        _PIPELINE = None
    _DEGRADED = _PIPELINE is None
    return _PIPELINE, _DEGRADED
