"""Brute-force cosine retrieval over stored detection embeddings.

Row counts are bounded by snippet retention (embeddings expire with their
audio), so an exact numpy top-k beats an ANN index on simplicity and recall.
The dequantised matrix is cached per (model, prep_version) and rebuilt when
the table's row count or newest ``created_ns`` changes. Matrix builds and dot
products run in a worker thread to keep the event loop free.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

from minimappr.classifiers.embedding_codec import QuantizedEmbedding, dequantize_codes
from minimappr.storage.detection_embedding_store import (
    DetectionEmbeddingTableState,
    StoredDetectionEmbedding,
)

_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class SimilarDetectionCandidate:
    detection_id: str
    similarity: float
    modality: str | None


@dataclass(frozen=True, slots=True)
class _EmbeddingMatrix:
    state: DetectionEmbeddingTableState
    detection_ids: tuple[str, ...]
    modalities: tuple[str | None, ...]
    # Unit rows, already centred when a reference mean applies.
    unit_vectors: np.ndarray


def _prepare_unit_vector(vector: np.ndarray, reference_mean: np.ndarray | None) -> np.ndarray:
    """Optionally subtract the reference mean, then renormalise.

    Non-negative embeddings crowd cosine similarities into a narrow high band;
    centring on a corpus mean spreads them. Stored vectors stay raw so the
    mean can change without a migration.
    """
    if reference_mean is None:
        return vector
    centred = vector - reference_mean
    norm = float(np.linalg.norm(centred))
    return centred / norm if norm > _EPSILON else np.zeros_like(centred)


def _build_matrix(
    state: DetectionEmbeddingTableState,
    rows: list[StoredDetectionEmbedding],
    reference_mean: np.ndarray | None,
) -> _EmbeddingMatrix:
    if rows:
        unit_vectors = np.stack(
            [
                _prepare_unit_vector(dequantize_codes(row.embedding.codes, row.embedding.scale), reference_mean)
                for row in rows
            ]
        ).astype(np.float32)
    else:
        unit_vectors = np.zeros((0, 0), dtype=np.float32)
    return _EmbeddingMatrix(
        state=state,
        detection_ids=tuple(row.detection_id for row in rows),
        modalities=tuple(row.modality for row in rows),
        unit_vectors=unit_vectors,
    )


def rank_similar_rows(
    matrix: _EmbeddingMatrix,
    query_unit_vector: np.ndarray,
    *,
    exclude_detection_id: str,
    min_similarity: float | None,
    modality: str | None,
) -> list[SimilarDetectionCandidate]:
    """Every eligible row, most similar first (callers page through it)."""
    if matrix.unit_vectors.size == 0 or matrix.unit_vectors.shape[1] != query_unit_vector.shape[0]:
        return []
    similarities = matrix.unit_vectors @ query_unit_vector.astype(np.float32)
    eligible = np.ones(similarities.shape[0], dtype=bool)
    if min_similarity is not None:
        eligible &= similarities >= float(min_similarity)
    if modality is not None:
        eligible &= np.array([row_modality == modality for row_modality in matrix.modalities], dtype=bool)
    eligible &= np.array([row_id != exclude_detection_id for row_id in matrix.detection_ids], dtype=bool)
    eligible_indices = np.flatnonzero(eligible)
    ordered = eligible_indices[np.argsort(-similarities[eligible_indices], kind="stable")]
    return [
        SimilarDetectionCandidate(
            detection_id=matrix.detection_ids[index],
            similarity=float(similarities[index]),
            modality=matrix.modalities[index],
        )
        for index in ordered
    ]


class DetectionEmbeddingSimilarityIndex:
    def __init__(self, reference_means: dict[tuple[str, str], np.ndarray] | None = None) -> None:
        # Keyed by (model, prep_version): a mean is only valid for the exact
        # embedding space it was computed in.
        self._reference_means = dict(reference_means or {})
        self._matrices: dict[tuple[str, str], _EmbeddingMatrix] = {}
        self._build_lock = asyncio.Lock()

    async def _matrix_for(self, storage, model: str, prep_version: str) -> _EmbeddingMatrix:
        key = (model, prep_version)
        async with self._build_lock:
            state = await storage.detection_embedding_table_state(model, prep_version)
            cached = self._matrices.get(key)
            if cached is not None and cached.state == state:
                return cached
            rows = await storage.load_detection_embeddings(model, prep_version)
            matrix = await asyncio.to_thread(_build_matrix, state, rows, self._reference_means.get(key))
            self._matrices[key] = matrix
            return matrix

    async def rank_similar(
        self,
        storage,
        *,
        query_detection_id: str,
        query_embedding: QuantizedEmbedding,
        min_similarity: float | None = None,
        modality: str | None = None,
    ) -> list[SimilarDetectionCandidate]:
        """Only rows with the query's model and prep version are comparable."""
        matrix = await self._matrix_for(storage, query_embedding.model, query_embedding.prep_version)
        query_unit_vector = _prepare_unit_vector(
            dequantize_codes(query_embedding.codes, query_embedding.scale),
            self._reference_means.get((query_embedding.model, query_embedding.prep_version)),
        )
        return await asyncio.to_thread(
            rank_similar_rows,
            matrix,
            query_unit_vector,
            exclude_detection_id=query_detection_id,
            min_similarity=min_similarity,
            modality=modality,
        )
