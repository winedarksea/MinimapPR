"""Retention passes over detections, snippets and large artifacts.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db`` /
``_write_guard`` / ``_commit_if_needed`` and the embedding mixin). Every pass
decides and mutates rows under the write guard, then unlinks the files those
rows owned after releasing it: ``exists``/``unlink`` on a slow disk must not
stall every other writer (the ingest batch commits share this guard).

File deletion happens after the commit. A crash between the two leaves a file
with no row, which the snippet orphan sweep reclaims; the reverse order would
leave rows pointing at audio that no longer exists.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from minimappr.classifiers.birdnet_threshold_set import birdnet_model_version_for_classification_features
from minimappr.cleanup_policy import CleanupPolicy
from minimappr.storage.detection_owned_files import (
    collect_detection_owned_file_paths,
    unlink_file_paths,
)

NANOSECONDS_PER_SECOND = 1_000_000_000
# Operator/config-owned rows that no age-based pass may touch.
PROTECTED_RETENTION_TIERS = frozenset({"config", "permanent"})

_OPERATIONAL_TTL_DELETE_SQL: tuple[tuple[str, str], ...] = (
    ("pings", "DELETE FROM pings WHERE retention_tier NOT IN ('config', 'permanent') AND timestamp_ns <= ?"),
    ("bit_reports", "DELETE FROM bit_reports WHERE timestamp_ns <= ?"),
    ("track_updates", "DELETE FROM track_updates WHERE timestamp_ns <= ?"),
    ("alerts", "DELETE FROM alerts WHERE timestamp_ns <= ?"),
    ("environment", "DELETE FROM environment WHERE timestamp_ns <= ?"),
    ("dropped_tracks", "DELETE FROM tracks WHERE status = 'dropped' AND last_seen_ns <= ?"),
)


def _feature_summary(raw: str | None) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _policy_match_context(row: Any) -> dict[str, Any]:
    features = _feature_summary(row["feature_summary_json"])
    return {
        "label": row["label"],
        "classifier": features.get("winner_member"),
        "retention_tier": row["retention_tier"],
        "trigger_source": "alert" if row["has_alert"] else None,
        # Without these, any rule carrying a confidence/label_source/review_state
        # criterion can never match (see RetentionMatchCriteria.matches).
        "confidence": row["label_confidence"],
        "label_source": features.get("label_source"),
        "review_state": row["review_state"],
        # W3-birdnet-cutover: judge BirdNET confidence on the scale of the model
        # that scored this row.
        "birdnet_model_version": birdnet_model_version_for_classification_features(features),
    }


def _is_older_than(timestamp_ns: int, max_age_seconds: float, now_ns: int) -> bool:
    return int(timestamp_ns) <= now_ns - int(max_age_seconds * NANOSECONDS_PER_SECOND)


class RetentionCleanupStoreMixin:
    async def list_detection_snippet_paths(self) -> list[str]:
        """Every snippet path a detection row references (snippet orphan sweep)."""
        rows = await (
            await self._require_db().execute("SELECT snippet_path FROM detections WHERE snippet_path IS NOT NULL")
        ).fetchall()
        return [str(row["snippet_path"]) for row in rows if row["snippet_path"]]

    async def cleanup_expired_snippets(self, now_ns: int) -> int:
        db = self._require_db()
        async with self._write_guard():
            rows = await (
                await db.execute(
                    """
                    SELECT id, snippet_path
                    FROM detections
                    WHERE snippet_path IS NOT NULL
                    AND snippet_expires_ns IS NOT NULL
                    AND snippet_expires_ns <= ?
                    """,
                    (now_ns,),
                )
            ).fetchall()
            detection_ids = [str(row["id"]) for row in rows]
            await db.executemany(
                "UPDATE detections SET snippet_path = NULL, snippet_expires_ns = NULL WHERE id = ?",
                ((detection_id,) for detection_id in detection_ids),
            )
            # Embeddings expire with the audio they describe.
            await self._delete_detection_embeddings_in_transaction(detection_ids)
            await self._commit_if_needed(db)
        await asyncio.to_thread(unlink_file_paths, [str(row["snippet_path"]) for row in rows])
        return len(rows)

    async def cleanup_policy_managed_files(
        self,
        *,
        now_ns: int,
        policy: CleanupPolicy,
        dry_run: bool = False,
    ) -> dict[str, int]:
        db = self._require_db()
        snippet_ids_to_clear: list[str] = []
        snippet_paths_to_delete: list[str] = []
        artifact_ids_to_delete: list[str] = []
        artifact_paths_to_delete: list[str] = []

        async with self._write_guard():
            snippet_rows = await (
                await db.execute(
                    """
                    SELECT d.id, d.snippet_path, d.timestamp_ns, d.label, d.retention_tier,
                           d.feature_summary_json, d.label_confidence, d.review_state,
                           EXISTS(SELECT 1 FROM alerts a WHERE a.detection_id = d.id) AS has_alert
                    FROM detections d
                    WHERE d.snippet_path IS NOT NULL
                    """
                )
            ).fetchall()
            for row in snippet_rows:
                if row["retention_tier"] in PROTECTED_RETENTION_TIERS:
                    continue
                max_age_seconds = policy.resolve_for_context(_policy_match_context(row)).snippet_max_age_seconds
                if max_age_seconds is None or not _is_older_than(row["timestamp_ns"], max_age_seconds, now_ns):
                    continue
                snippet_ids_to_clear.append(str(row["id"]))
                if row["snippet_path"]:
                    snippet_paths_to_delete.append(str(row["snippet_path"]))
            if snippet_ids_to_clear and not dry_run:
                await db.executemany(
                    "UPDATE detections SET snippet_path = NULL, snippet_expires_ns = NULL WHERE id = ?",
                    ((detection_id,) for detection_id in snippet_ids_to_clear),
                )
                await self._delete_detection_embeddings_in_transaction(snippet_ids_to_clear)

            artifact_rows = await (
                await db.execute(
                    """
                    SELECT la.id, la.path, la.created_ns, la.retention_tier,
                           COALESCE(d.label, t.label) AS label,
                           d.feature_summary_json, d.label_confidence, d.review_state,
                           EXISTS(SELECT 1 FROM alerts a WHERE a.detection_id = d.id) AS has_alert
                    FROM large_artifacts la
                    LEFT JOIN detections d ON d.id = la.source_detection_id
                    LEFT JOIN tracks t ON t.id = la.source_track_id
                    """
                )
            ).fetchall()
            for row in artifact_rows:
                if row["retention_tier"] in PROTECTED_RETENTION_TIERS:
                    continue
                max_age_seconds = policy.resolve_for_context(_policy_match_context(row)).artifact_max_age_seconds
                if max_age_seconds is None or not _is_older_than(row["created_ns"], max_age_seconds, now_ns):
                    continue
                artifact_ids_to_delete.append(str(row["id"]))
                if row["path"]:
                    artifact_paths_to_delete.append(str(row["path"]))
            if artifact_ids_to_delete and not dry_run:
                await db.executemany(
                    "DELETE FROM large_artifacts WHERE id = ?",
                    ((artifact_id,) for artifact_id in artifact_ids_to_delete),
                )

            if not dry_run:
                await self._commit_if_needed(db)

        snippet_outcome = await asyncio.to_thread(unlink_file_paths, snippet_paths_to_delete, dry_run=dry_run)
        artifact_outcome = await asyncio.to_thread(unlink_file_paths, artifact_paths_to_delete, dry_run=dry_run)
        return {
            # Files present on disk that this pass removes (or would, on a dry run).
            "snippet_files_deleted": snippet_outcome.existing_files - snippet_outcome.delete_errors,
            "snippet_records_cleared": len(snippet_ids_to_clear),
            "artifact_files_deleted": artifact_outcome.existing_files - artifact_outcome.delete_errors,
            "artifact_rows_deleted": len(artifact_ids_to_delete),
            "file_delete_errors": snippet_outcome.delete_errors + artifact_outcome.delete_errors,
        }

    async def cleanup_retention(
        self,
        *,
        now_ns: int,
        tier_ttls_seconds: dict[str, int],
        operational_ttls_seconds: dict[str, int] | None = None,
    ) -> dict[str, int]:
        db = self._require_db()
        summary = {
            "observations": 0,
            "detections": 0,
            "pings": 0,
            "large_artifacts": 0,
            "bit_reports": 0,
            "track_updates": 0,
            "alerts": 0,
            "environment": 0,
            "dropped_tracks": 0,
            "file_delete_errors": 0,
        }
        operational_ttls = operational_ttls_seconds or {}
        prune_pings_by_operational_ttl = "pings" in operational_ttls
        file_paths_to_delete: list[str] = []

        async with self._write_guard():
            for tier, ttl_s in tier_ttls_seconds.items():
                if tier in PROTECTED_RETENTION_TIERS or ttl_s < 0:
                    continue
                threshold_ns = now_ns - int(ttl_s * NANOSECONDS_PER_SECOND)

                obs_cursor = await db.execute(
                    "DELETE FROM observations WHERE retention_tier = ? AND created_ns <= ?",
                    (tier, threshold_ns),
                )
                summary["observations"] += max(0, obs_cursor.rowcount)

                # Collected before the DELETE: it cascades the training_examples
                # rows away, and their files would be unreachable afterwards.
                file_paths_to_delete.extend(
                    await collect_detection_owned_file_paths(
                        db, "d.retention_tier = ? AND d.timestamp_ns <= ?", (tier, threshold_ns)
                    )
                )
                det_cursor = await db.execute(
                    "DELETE FROM detections WHERE retention_tier = ? AND timestamp_ns <= ?",
                    (tier, threshold_ns),
                )
                summary["detections"] += max(0, det_cursor.rowcount)

                if not prune_pings_by_operational_ttl:
                    ping_cursor = await db.execute(
                        "DELETE FROM pings WHERE retention_tier = ? AND timestamp_ns <= ?",
                        (tier, threshold_ns),
                    )
                    summary["pings"] += max(0, ping_cursor.rowcount)

                artifact_where = (
                    "retention_tier = ? AND ((expires_ns IS NOT NULL AND expires_ns <= ?) OR created_ns <= ?)"
                )
                artifact_rows = await (
                    await db.execute(f"SELECT path FROM large_artifacts WHERE {artifact_where}", (tier, now_ns, threshold_ns))
                ).fetchall()
                file_paths_to_delete.extend(str(row["path"]) for row in artifact_rows if row["path"])
                artifact_cursor = await db.execute(
                    f"DELETE FROM large_artifacts WHERE {artifact_where}", (tier, now_ns, threshold_ns)
                )
                summary["large_artifacts"] += max(0, artifact_cursor.rowcount)

            for key, sql in _OPERATIONAL_TTL_DELETE_SQL:
                ttl_s = operational_ttls.get(key)
                if ttl_s is None or ttl_s < 0:
                    continue
                cursor = await db.execute(sql, (now_ns - int(ttl_s * NANOSECONDS_PER_SECOND),))
                summary[key] += max(0, cursor.rowcount)

            await self._commit_if_needed(db)

        outcome = await asyncio.to_thread(unlink_file_paths, file_paths_to_delete)
        summary["file_delete_errors"] = outcome.delete_errors
        return summary
