"""API endpoints.

    GET  /api/health  -> liveness + whether real models are loaded
    POST /api/check   -> classify a claim (see CheckRequestSerializer)

Response contract (matches the architecture doc):
    {
      "stage": "retrieval" | "classification" | "degraded",
      "verdict": "hoaks_terverifikasi" | "indikasi_hoaks" | "cenderung_valid",
      "confidence": 0.0-1.0,
      "matches":   [ {title, url, score} ],
      "highlights":[ {token, weight} ],
      "latency_ms": int
    }
"""
from __future__ import annotations

import time

from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.model_loader import get_pipeline
from api.serializers import CheckRequestSerializer


@api_view(["GET"])
def health(_request):
    _, degraded = get_pipeline()
    return Response({"status": "ok", "mode": "degraded" if degraded else "ready"})


@api_view(["POST"])
def check(request):
    serializer = CheckRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    data = serializer.validated_data

    text = data.get("text") or _extract_from_url(data["url"])
    if not text.strip():
        return Response({"error": "Could not extract any text."}, status=422)

    started = time.perf_counter()
    pipeline, degraded = get_pipeline()

    if degraded:
        payload = _degraded_response(text)
    else:
        result = pipeline.check(text)
        payload = result.to_dict()
        if data.get("explain") and result.stage == "classification":
            payload["highlights"] = _explain(text, pipeline)

    payload["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return Response(payload)


def _extract_from_url(url: str) -> str:
    try:
        import trafilatura

        html = trafilatura.fetch_url(url)
        return trafilatura.extract(html) or ""
    except Exception:
        return ""


def _explain(text: str, pipeline):
    """Run LIME over the loaded classifier. Slow (~5-20s) — only on request."""
    from hoaks.explain.lime_explainer import explain

    def proba_fn(batch):
        return [[1 - p, p] for p in (pipeline.classifier.predict_proba(t) for t in batch)]

    return explain(text, proba_fn)


def _degraded_response(text: str) -> dict:
    """Deterministic stub so the UI is demoable before models exist.
    Clearly labelled 'degraded' — never presented as a real prediction."""
    p = min(0.99, 0.4 + len(text) % 50 / 100)
    return {
        "stage": "degraded",
        "verdict": "indikasi_hoaks" if p >= 0.5 else "cenderung_valid",
        "confidence": round(p if p >= 0.5 else 1 - p, 3),
        "matches": [],
        "highlights": [],
        "note": "Model belum dilatih. Ini respons stub untuk pengembangan UI.",
    }
