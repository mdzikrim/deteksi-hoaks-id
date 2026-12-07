"""Two-stage hybrid inference — the product-level differentiator.

    stage 1  retrieval  -> is this claim already a debunked hoax? (precise, cited)
    stage 2  classifier -> if not found, IndoBERT gives an *indication* + score

This is what neither the academic prototypes (classifier only) nor the public
Kalimasada chatbot (keyword lookup only) do.

Either component can be injected on its own, so the API can start serving while
the other is still training. With retrieval alone, a claim that clears the
similarity threshold gets a cited verdict and anything else raises, since no
stage is left to answer it. Wire up the classifier before taking real traffic.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CheckResult:
    stage: str  # "retrieval" | "classification"
    verdict: str  # "hoaks_terverifikasi" | "indikasi_hoaks" | "cenderung_valid"
    confidence: float
    matches: list = field(default_factory=list)
    highlights: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__


class HoaxPipeline:
    def __init__(self, index=None, classifier=None, threshold: float = 0.5):
        """index: FactCheckIndex | None, classifier: IndoBertClassifier | None."""
        self.index = index
        self.classifier = classifier
        self.threshold = threshold

    def check(self, text: str) -> CheckResult:
        # --- stage 1: retrieval ------------------------------------------
        if self.index is not None:
            match = self.index.best_match(text)
            if match is not None:
                return CheckResult(
                    stage="retrieval",
                    verdict="hoaks_terverifikasi",
                    confidence=match["score"],
                    matches=[match],
                )
        # --- stage 2: classification -------------------------------------
        if self.classifier is None:
            raise RuntimeError("No classifier loaded and no retrieval match found.")
        p_hoaks = self.classifier.predict_proba(text)
        verdict = "indikasi_hoaks" if p_hoaks >= self.threshold else "cenderung_valid"
        confidence = p_hoaks if p_hoaks >= self.threshold else 1 - p_hoaks
        return CheckResult(stage="classification", verdict=verdict, confidence=confidence)
