"""Semantic retrieval over the TurnBackHoax fact-check archive (stage 1).

If an incoming claim closely matches a hoax Mafindo already debunked, we can
return that verified rebuttal (with a human-checked source) instead of guessing
with the classifier. Uses sentence-transformers embeddings + a FAISS index.

Heavy deps imported lazily, same rationale as indobert.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from hoaks.config import EMBEDDING_MODEL, RETRIEVAL_THRESHOLD


class FactCheckIndex:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.meta: list[dict] = []

    def build(self, records: list[dict], text_key: str = "text") -> None:
        """records: the hoax fact-check rows (each keeps title/url for display)."""
        import faiss
        import numpy as np

        emb = self.encoder.encode(
            [r[text_key] for r in records], normalize_embeddings=True, show_progress_bar=True
        )
        emb = np.asarray(emb, dtype="float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])  # cosine via normalized dot product
        self.index.add(emb)
        self.meta = records

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Return top-k matches with a cosine `score` in [0, 1], best first."""
        import numpy as np

        q = self.encoder.encode([query], normalize_embeddings=True)
        scores, idxs = self.index.search(np.asarray(q, dtype="float32"), k)
        hits = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            m = self.meta[idx]
            hits.append({"score": float(score), "title": m.get("title"), "url": m.get("url")})
        return hits

    def best_match(self, query: str, threshold: float = RETRIEVAL_THRESHOLD) -> dict | None:
        hits = self.search(query, k=1)
        if hits and hits[0]["score"] >= threshold:
            return hits[0]
        return None

    def save(self, directory: str | Path) -> None:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        # encoding is explicit: write_text would otherwise use the platform default,
        # which is cp1252 on Windows and cannot represent the fact-check text.
        (directory / "meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False), encoding="utf-8"
        )

    def load(self, directory: str | Path) -> "FactCheckIndex":
        import faiss

        directory = Path(directory)
        self.index = faiss.read_index(str(directory / "index.faiss"))
        self.meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return self
