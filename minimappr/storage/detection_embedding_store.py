"""``detection_embeddings`` table: compact clip embeddings for similarity search.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db`` /
``_write_guard`` / ``_commit_if_needed``). A row exists only while its
detection's audio snippet does: it is written with a kept snippet and deleted
wherever the snippet is cleared, so "find similar" never surfaces a match whose
audio is gone. Deleting the detection row cascades (``foreign_keys=ON``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from minimappr.classifiers.embedding_codec import QuantizedEmbedding

DETECTION_EMBEDDINGS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS detection_embeddings (
    detection_id TEXT PRIMARY KEY REFERENCES detections(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    prep_version TEXT NOT NULL,
    dim INTEGER NOT NULL,
    scale REAL NOT NULL,
    vec BLOB NOT NULL,
    modality TEXT,
    created_ns INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detection_embeddings_model_prep
    ON detection_embeddings(model, prep_version);
-- Similarity-cache change token. Triggers (not app code) bump it so FK
-- cascades and writes from the other process role invalidate too; a
-- count/max-timestamp token misses an in-place replacement of an older row.
CREATE TABLE IF NOT EXISTS detection_embeddings_generation (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 0),
    generation INTEGER NOT NULL
);
INSERT OR IGNORE INTO detection_embeddings_generation (singleton, generation) VALUES (0, 0);
CREATE TRIGGER IF NOT EXISTS detection_embeddings_generation_after_insert
    AFTER INSERT ON detection_embeddings
    BEGIN UPDATE detection_embeddings_generation SET generation = generation + 1; END;
CREATE TRIGGER IF NOT EXISTS detection_embeddings_generation_after_update
    AFTER UPDATE ON detection_embeddings
    BEGIN UPDATE detection_embeddings_generation SET generation = generation + 1; END;
CREATE TRIGGER IF NOT EXISTS detection_embeddings_generation_after_delete
    AFTER DELETE ON detection_embeddings
    BEGIN UPDATE detection_embeddings_generation SET generation = generation + 1; END;
"""


@dataclass(frozen=True, slots=True)
class StoredDetectionEmbedding:
    detection_id: str
    embedding: QuantizedEmbedding
    modality: str | None
    created_ns: int


@dataclass(frozen=True, slots=True)
class DetectionEmbeddingTableState:
    """Cheap change token for the similarity matrix cache: bumped by every
    embedding insert, replace or delete (table-wide, so coarse but exact)."""

    mutation_generation: int


def _stored_embedding_from_row(row) -> StoredDetectionEmbedding:
    return StoredDetectionEmbedding(
        detection_id=str(row["detection_id"]),
        embedding=QuantizedEmbedding(
            model=str(row["model"]),
            prep_version=str(row["prep_version"]),
            dim=int(row["dim"]),
            scale=float(row["scale"]),
            codes=bytes(row["vec"]),
        ),
        modality=row["modality"],
        created_ns=int(row["created_ns"]),
    )


class DetectionEmbeddingStoreMixin:
    async def _ensure_detection_embeddings_table(self) -> None:
        await self._require_db().executescript(DETECTION_EMBEDDINGS_TABLE_DDL)

    async def upsert_detection_embedding(
        self,
        *,
        detection_id: str,
        embedding: QuantizedEmbedding,
        modality: str | None,
        created_ns: int,
    ) -> None:
        """Replace semantics: a re-rendered reporting window rewrites its snippet."""
        db = self._require_db()
        async with self._write_guard():
            await db.execute(
                "INSERT OR REPLACE INTO detection_embeddings "
                "(detection_id, model, prep_version, dim, scale, vec, modality, created_ns) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    detection_id,
                    embedding.model,
                    embedding.prep_version,
                    embedding.dim,
                    embedding.scale,
                    embedding.codes,
                    modality,
                    int(created_ns),
                ),
            )
            await self._commit_if_needed(db)

    async def delete_detection_embedding(self, detection_id: str) -> None:
        """A snippet rewritten without a vector must not keep the old audio's."""
        db = self._require_db()
        async with self._write_guard():
            await db.execute("DELETE FROM detection_embeddings WHERE detection_id = ?", (detection_id,))
            await self._commit_if_needed(db)

    async def _delete_detection_embeddings_in_transaction(self, detection_ids: Iterable[str]) -> None:
        """Caller holds the write guard and commits (snippet-clear paths)."""
        await self._require_db().executemany(
            "DELETE FROM detection_embeddings WHERE detection_id = ?",
            ((detection_id,) for detection_id in detection_ids),
        )

    async def get_detection_embedding(self, detection_id: str) -> StoredDetectionEmbedding | None:
        row = await (
            await self._require_db().execute(
                "SELECT * FROM detection_embeddings WHERE detection_id = ? LIMIT 1",
                (detection_id,),
            )
        ).fetchone()
        return _stored_embedding_from_row(row) if row is not None else None

    async def detection_embedding_table_state(self) -> DetectionEmbeddingTableState:
        row = await (
            await self._require_db().execute(
                "SELECT generation FROM detection_embeddings_generation WHERE singleton = 0"
            )
        ).fetchone()
        return DetectionEmbeddingTableState(mutation_generation=int(row["generation"]) if row is not None else 0)

    async def load_detection_embeddings(self, model: str, prep_version: str) -> list[StoredDetectionEmbedding]:
        rows = await (
            await self._require_db().execute(
                "SELECT * FROM detection_embeddings WHERE model = ? AND prep_version = ? "
                "ORDER BY created_ns",
                (model, prep_version),
            )
        ).fetchall()
        return [_stored_embedding_from_row(row) for row in rows]

    async def get_detections_by_ids(self, detection_ids: list[str]) -> dict[str, dict]:
        """Detection payloads (API shape) keyed by id; missing ids are absent."""
        if not detection_ids:
            return {}
        placeholders = ",".join("?" for _ in detection_ids)
        rows = await (
            await self._require_db().execute(
                f"SELECT * FROM detections WHERE id IN ({placeholders})",
                tuple(detection_ids),
            )
        ).fetchall()
        return {str(row["id"]): self._row_to_detection(row).model_dump(mode="json") for row in rows}
