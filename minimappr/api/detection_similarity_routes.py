"""``GET /api/v1/detections/{id}/similar`` (``detection_similarity_router``).

Response: ``[{"detection": <detection payload>, "similarity": float}]``, most
similar first. Only detections that still have retained audio carry an
embedding, so every match is playable via ``/api/v1/detections/{id}/audio``.
404 when the query detection has no stored embedding (no snippet was kept, or
it has expired).
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import APIRouter, HTTPException, Query, Request

from minimappr.core.embedding_similarity import DetectionEmbeddingSimilarityIndex

detection_similarity_router = APIRouter()

SIMILARITY_INDEX_STATE_ATTRIBUTE = "detection_embedding_similarity_index"


@dataclass(frozen=True, slots=True)
class DetectionSimilarityApiConfig:
    default_limit: int = 20
    max_limit: int = 200
    # Label filtering happens after ranking (labels change under review, so
    # they are not cached with the matrix); fetch this many candidates per
    # page of ``limit`` to keep round-trips low.
    label_filter_page_multiplier: int = 4


DETECTION_SIMILARITY_API_CONFIG = DetectionSimilarityApiConfig()


def _similarity_index(state) -> DetectionEmbeddingSimilarityIndex:
    index = getattr(state, SIMILARITY_INDEX_STATE_ATTRIBUTE, None)
    if index is None:
        index = DetectionEmbeddingSimilarityIndex()
        setattr(state, SIMILARITY_INDEX_STATE_ATTRIBUTE, index)
    return index


def _detection_matches_label(detection: dict, label: str) -> bool:
    wanted = label.strip().lower()
    return any(
        str(detection.get(field) or "").strip().lower() == wanted
        for field in ("label", "review_label")
    )


@detection_similarity_router.get("/api/v1/detections/{detection_id}/similar")
async def similar_detections(
    detection_id: str,
    request: Request,
    limit: int = Query(
        default=DETECTION_SIMILARITY_API_CONFIG.default_limit,
        ge=1,
        le=DETECTION_SIMILARITY_API_CONFIG.max_limit,
    ),
    min_similarity: float | None = Query(default=None, ge=-1.0, le=1.0),
    label: str | None = Query(default=None),
    modality: str | None = Query(default=None),
) -> list[dict]:
    state = request.app.state
    if not hasattr(state, "storage"):
        raise RuntimeError("Storage is not initialized")
    storage = state.storage
    stored = await storage.get_detection_embedding(detection_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Detection has no stored embedding")
    candidates = await _similarity_index(state).rank_similar(
        storage,
        query_detection_id=detection_id,
        query_embedding=stored.embedding,
        min_similarity=min_similarity,
        modality=modality,
    )
    page_size = limit * (DETECTION_SIMILARITY_API_CONFIG.label_filter_page_multiplier if label else 1)
    results: list[dict] = []
    for page_start in range(0, len(candidates), page_size):
        page = candidates[page_start : page_start + page_size]
        detections = await storage.get_detections_by_ids([candidate.detection_id for candidate in page])
        for candidate in page:
            detection = detections.get(candidate.detection_id)
            if detection is None:
                continue  # deleted between ranking and lookup
            if label and not _detection_matches_label(detection, label):
                continue
            results.append({"detection": detection, "similarity": candidate.similarity})
            if len(results) >= limit:
                return results
    return results
