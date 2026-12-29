"""Shared cleanup service for CLI and server housekeeping."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from minimappr.api.capture_work_dir import DEFAULT_CAPTURE_WORK_DIR
from minimappr.capture_dir_retention import remove_expired_capture_entries
from minimappr.cleanup_file_removal import (
    remove_known_runtime_cache_paths,
    remove_path_async,
    remove_tree_async,
)
from minimappr.cleanup_policy import CleanupPolicy, RetentionActions, RetentionMatchCriteria, RetentionRule
from minimappr.cleanup_steps import CleanupStepRunner
from minimappr.config import Settings
# --- Field Mode W3-birdnet-cutover ---
from minimappr.classifiers.birdnet_threshold_set import BIRDNET_V24_MODEL_VERSION, BIRDNET_V3_MODEL_VERSION
from minimappr.classifiers.birdnet_v3_label_migration import (
    birdnet_v3_label_migration_active,
    load_birdnet_v24_to_v3_translator,
    migrate_retention_rules_for_birdnet_v3,
)
# --- end Field Mode W3-birdnet-cutover ---
from minimappr.core.retention_limits import long_tier_retention_seconds_in_force
from minimappr.core.snippet_orphan_sweep import run_snippet_orphan_sweep
from minimappr.effector_snapshot_retention import run_effector_snapshot_retention
from minimappr.evidence_clip_retention import (
    EvidencePolicyScan,
    run_evidence_clip_retention,
    run_evidence_orphan_sweep,
)
from minimappr.interfaces import StorageBackend
from minimappr.recording_objects_retention import run_recording_objects_retention
from minimappr.storage.expired_row_scan import KeptRowScanProgress
from minimappr.storage.retention_batching import PolicyScanProgress
from minimappr.storage.retention_cleanup_store import ROWS_A_POLICY_CAN_PROTECT

logger = logging.getLogger(__name__)


def builtin_retention_rules(settings: Settings) -> list[RetentionRule]:
    """Classifier retention defaults, expressed as policy rules.

    They are rules rather than hard-coded branches so user-managed label rules
    in ``retention_policy.json`` remain an additive, backwards-compatible escape
    hatch.  Rules are applied in ascending priority with last-write-wins, so the
    alert rule is deliberately the highest: alert evidence always wins.

    BirdNET is split in two.  The base rule gives every BirdNET result the short
    bucket; the ``-confident`` rule promotes only results at or above the trigger
    threshold to the long bucket.  Without the split, 30 days of storage went to
    sub-threshold noise (82% of live BirdNET snippets were the ``unknown``
    negative label).
    """

    return [
        RetentionRule(
            "builtin-yamnet",
            -100,
            RetentionMatchCriteria(classifier="yamnet"),
            RetentionActions(
                snippet_max_age_seconds=settings.retention_yamnet_audio_seconds,
                artifact_max_age_seconds=settings.retention_yamnet_audio_seconds,
            ),
        ),
        RetentionRule(
            "builtin-birdnet",
            -100,
            RetentionMatchCriteria(classifier="birdnet"),
            RetentionActions(
                snippet_max_age_seconds=settings.retention_short_seconds,
                artifact_max_age_seconds=settings.retention_short_seconds,
            ),
        ),
        # --- Field Mode W3-birdnet-cutover --- one confident rule per BirdNET
        # scale, keyed on the model that scored the row (not the configured
        # one): cleanup re-judges stored rows, and switching versions must not
        # re-bucket (delete) rows the other model scored.
        RetentionRule(
            "builtin-birdnet-confident",
            -99,
            RetentionMatchCriteria(
                classifier="birdnet",
                confidence_min=settings.birdnet_trigger_min_confidence,
                birdnet_model_version=BIRDNET_V24_MODEL_VERSION,
            ),
            RetentionActions(
                snippet_max_age_seconds=settings.retention_birdnet_audio_seconds,
                artifact_max_age_seconds=settings.retention_birdnet_audio_seconds,
            ),
        ),
        RetentionRule(
            "builtin-birdnet-v3-confident",
            -99,
            RetentionMatchCriteria(
                classifier="birdnet",
                confidence_min=settings.birdnet_v3_trigger_min_confidence,
                birdnet_model_version=BIRDNET_V3_MODEL_VERSION,
            ),
            RetentionActions(
                snippet_max_age_seconds=settings.retention_birdnet_audio_seconds,
                artifact_max_age_seconds=settings.retention_birdnet_audio_seconds,
            ),
        ),
        # --- end Field Mode W3-birdnet-cutover ---
        RetentionRule(
            "builtin-drone",
            -100,
            RetentionMatchCriteria(classifier="drone_head"),
            RetentionActions(
                snippet_max_age_seconds=settings.retention_drone_audio_seconds,
                artifact_max_age_seconds=settings.retention_drone_audio_seconds,
            ),
        ),
        RetentionRule(
            "builtin-alert",
            10_000,
            RetentionMatchCriteria(trigger_source="alert"),
            RetentionActions(
                snippet_max_age_seconds=settings.retention_alert_audio_seconds,
                artifact_max_age_seconds=settings.retention_alert_audio_seconds,
            ),
        ),
    ]


def retention_tier_row_ttls_seconds(settings: Settings) -> dict[str, int]:
    """Row age limit per retention tier (detections, observations, pings, artifacts).

    Short is the default tier: its rows are lightweight metadata kept for
    ``retention_detection_metadata_seconds`` while audio is pruned by the policy
    pass. ``retention_short_seconds`` is that audio bucket, not a row TTL.
    """
    return {
        "ephemeral": settings.retention_ephemeral_seconds,
        "short": settings.retention_detection_metadata_seconds,
        "long": long_tier_retention_seconds_in_force(settings),
        "experiment": settings.retention_experiment_seconds,
    }


def load_cleanup_policy(settings: Settings, policy_path: Path | None = None) -> CleanupPolicy:
    """Merge the builtin classifier rules with the user policy file.

    Shared by the cleanup pass and by ``DetectionAssembler`` so the
    ``snippet_expires_ns`` written at detection time reflects the same decision
    the deleter will later make. Unknown keys are ignored here; whoever deletes
    must call ``require_no_ignored_keys`` on the result.
    """

    path = policy_path or settings.retention_policy_path
    policy = CleanupPolicy.from_file(
        path,
        default_snippet_max_age_seconds=settings.retention_short_seconds,
        default_artifact_max_age_seconds=settings.retention_experiment_seconds,
    )
    for rule in policy.rules:
        rule.is_set_by_operator = True
    builtin_rules = builtin_retention_rules(settings)
    merged_policy = CleanupPolicy(
        version=policy.version,
        defaults=policy.defaults,
        rules=[*builtin_rules, *policy.rules],
        ignored_file_keys=policy.ignored_file_keys,
    )
    # --- Field Mode W3-birdnet-cutover --- v2.4-keyed user rules keep matching
    # V3 rows (in memory; builtins are already per-scale). Migrated on the
    # *sorted* list so each V3 clone sits at its original's position:
    # last-write-wins resolution must not change because a clone's id sorts
    # differently.
    if birdnet_v3_label_migration_active(settings):
        merged_policy.rules, report = migrate_retention_rules_for_birdnet_v3(
            merged_policy.rules,
            load_birdnet_v24_to_v3_translator(),
            skip_rule_ids=frozenset(rule.rule_id for rule in builtin_rules),
        )
        report.log_unmapped("retention rule")
    # --- end Field Mode W3-birdnet-cutover ---
    return merged_policy


class CleanupService:
    """Coordinates destructive and policy-driven cleanup operations."""

    def __init__(self, *, settings: Settings, storage: StorageBackend | None = None) -> None:
        self._settings = settings
        self._storage = storage
        self._last_sqlite_maintenance_ns: int | None = None
        self._last_snippet_orphan_sweep_ns: int | None = None
        self._last_evidence_orphan_sweep_ns: int | None = None
        self._evidence_policy_scan = EvidencePolicyScan(rows_per_cycle=settings.retention_policy_rows_per_cycle)
        self._policy_scan_progress = PolicyScanProgress(rows_per_call=settings.retention_policy_rows_per_cycle)
        self._kept_row_progress = KeptRowScanProgress()
        self._last_cycle_seconds: float | None = None
        self._last_cycle_completed_ns: int | None = None
        self._last_cycle_finished_ns: int | None = None
        self._steps = CleanupStepRunner()

    @property
    def settings(self) -> Settings:
        return self._settings

    def with_overrides(
        self,
        *,
        db_path: Path | None = None,
        snippet_dir: Path | None = None,
        artifact_dir: Path | None = None,
        training_dataset_dir: Path | None = None,
        retention_policy_path: Path | None = None,
    ) -> "CleanupService":
        return CleanupService(
            settings=replace(
                self._settings,
                db_path=db_path or self._settings.db_path,
                snippet_dir=snippet_dir or self._settings.snippet_dir,
                large_artifact_dir=artifact_dir or self._settings.large_artifact_dir,
                training_dataset_dir=training_dataset_dir or self._settings.training_dataset_dir,
                retention_policy_path=retention_policy_path or self._settings.retention_policy_path,
            ),
            storage=self._storage,
        )

    def load_policy(self, policy_path: Path | None = None) -> CleanupPolicy:
        path = policy_path or self._settings.retention_policy_path
        policy = load_cleanup_policy(self._settings, path)
        policy.require_no_ignored_keys(path)
        return policy

    async def run_partial_cleanup(
        self,
        *,
        now_ns: int | None = None,
        policy_path: Path | None = None,
        policy: CleanupPolicy | None = None,
        dry_run: bool = False,
        progress: PolicyScanProgress | None = None,
    ) -> dict[str, Any]:
        """Apply the retention policy (``policy``, else the file's) to every row, or to the next page of ``progress``."""
        if self._storage is None:
            raise RuntimeError("Partial cleanup requires an initialized storage backend")
        effective_now_ns = now_ns if now_ns is not None else time.time_ns()
        # Re-read every time, so an edited policy file applies without a restart.
        policy = policy or await asyncio.to_thread(self.load_policy, policy_path)
        summary = await self._storage.cleanup_policy_managed_files(
            now_ns=effective_now_ns,
            policy=policy,
            dry_run=dry_run,
            progress=progress,
        )
        return {
            "mode": "partial",
            "dry_run": dry_run,
            "now_ns": effective_now_ns,
            "policy_path": str(policy_path or self._settings.retention_policy_path),
            "summary": summary,
        }

    def housekeeping_status(self) -> dict[str, Any]:
        """How the last cycle and each of its steps went, and how far the policy pass is.

        ``last_cycle_finished_ns`` moves with every cycle, ``last_cycle_completed_ns``
        only while no step is failing.
        """
        return {
            "last_cycle_seconds": self._last_cycle_seconds,
            "last_cycle_finished_ns": self._last_cycle_finished_ns,
            "last_cycle_completed_ns": self._last_cycle_completed_ns,
            "steps": self._steps.status(),
            "policy_rows_per_cycle": self._policy_scan_progress.rows_per_call,
            "full_policy_passes_completed": self._policy_scan_progress.snippet_passes_completed,
        }

    async def run_housekeeping_cycle(
        self,
        *,
        now_ns: int | None = None,
        dry_run: bool = False,
        force_sqlite_maintenance: bool = False,
    ) -> dict[str, Any]:
        if self._storage is None:
            raise RuntimeError("Housekeeping requires an initialized storage backend")
        effective_now_ns = now_ns if now_ns is not None else time.time_ns()
        cycle_started_seconds = time.monotonic()
        # What the operator wants kept is unknown while the file is broken or has unknown keys. Until then
        # nothing goes that a policy could protect, nor the alerts that evidence belongs to.
        loaded_policy = await self._steps.run("retention policy file", asyncio.to_thread(self.load_policy))
        policy = loaded_policy if isinstance(loaded_policy, CleanupPolicy) else None
        held_back = None if policy is not None else {**loaded_policy, "held_back": True}
        partial_summary = held_back or await self._steps.run("policy cleanup", self.run_partial_cleanup(
            now_ns=effective_now_ns,
            policy=policy,
            dry_run=dry_run,
            # A dry run reports what is due in the whole table, not in one page.
            progress=None if dry_run else self._policy_scan_progress,
        ))
        retention_summary = await self._steps.run("row retention", self._storage.cleanup_retention(
            policy=policy,
            kept_row_progress=self._kept_row_progress,
            held_back_rows=ROWS_A_POLICY_CAN_PROTECT if policy is None else frozenset(),
            now_ns=effective_now_ns,
            dry_run=dry_run,
            tier_ttls_seconds=retention_tier_row_ttls_seconds(self._settings),
            operational_ttls_seconds={
                "bit_reports": self._settings.retention_bit_reports_seconds,
                "pings": self._settings.retention_pings_seconds,
                "track_updates": self._settings.retention_track_updates_seconds,
                "alerts": self._settings.retention_alerts_seconds,
                "alert_actions": self._settings.retention_alert_actions_seconds,
                "environment": self._settings.retention_environment_seconds,
                "dropped_tracks": self._settings.retention_dropped_tracks_seconds,
                "audio_outages": self._settings.retention_audio_outages_seconds,
                "audio_streams": self._settings.retention_audio_outages_seconds,
                "audio_loss_daily": self._settings.retention_audio_outages_seconds,
                "detection_list_changes": self._settings.retention_detection_list_changes_seconds,
            },
        ))
        arguments = {
            "settings": self._settings, "storage": self._storage, "now_ns": effective_now_ns, "dry_run": dry_run
        }
        transcripts_deleted = await self._steps.run(
            "transcript retention", self._delete_old_transcripts(now_ns=effective_now_ns, dry_run=dry_run)
        )
        snippet_orphan_summary = held_back or await self._sweep_snippet_orphans_when_due(
            now_ns=effective_now_ns, dry_run=dry_run
        )
        evidence_summary = held_back or await self._run_evidence_housekeeping(now_ns=effective_now_ns, dry_run=dry_run)
        recording_objects_summary = await self._steps.run(
            "recording-objects retention", run_recording_objects_retention(**arguments)
        )
        effector_snapshot_summary = await self._steps.run(
            "effector snapshot retention", run_effector_snapshot_retention(**arguments)
        )
        sqlite_maintenance_due = self._sqlite_maintenance_due(
            effective_now_ns,
            force=force_sqlite_maintenance,
        )
        maintenance_summary = None
        if sqlite_maintenance_due:
            maintenance_summary = await self._steps.run("SQLite maintenance", self._maintain_sqlite(effective_now_ns))
        self._last_cycle_seconds = time.monotonic() - cycle_started_seconds
        self._last_cycle_finished_ns = time.time_ns()
        if not self._steps.any_step_is_failing:
            self._last_cycle_completed_ns = self._last_cycle_finished_ns
        return {
            "mode": "housekeeping",
            "dry_run": dry_run,
            "now_ns": effective_now_ns,
            "partial_cleanup": partial_summary.get("summary", partial_summary),
            "retention_cleanup": retention_summary,
            "transcripts_deleted": transcripts_deleted,
            "snippet_orphan_sweep": snippet_orphan_summary,
            "evidence_clips": evidence_summary,
            "recording_objects": recording_objects_summary,
            "effector_snapshots": effector_snapshot_summary,
            "sqlite_maintenance": maintenance_summary,
            "sqlite_maintenance_due": sqlite_maintenance_due,
            "sqlite_maintenance_interval_seconds": self._settings.sqlite_maintenance_interval_seconds,
        }

    async def _run_evidence_housekeeping(self, *, now_ns: int, dry_run: bool) -> dict[str, Any]:
        arguments = {"settings": self._settings, "storage": self._storage, "now_ns": now_ns, "dry_run": dry_run}
        summary: dict[str, Any] = await self._steps.run("evidence clip retention", run_evidence_clip_retention(
            **arguments, policy_scan=None if dry_run else self._evidence_policy_scan
        ))
        if _interval_elapsed(
            self._last_evidence_orphan_sweep_ns, now_ns, self._settings.snippet_orphan_sweep_interval_seconds
        ):
            if not dry_run:
                self._last_evidence_orphan_sweep_ns = now_ns
            summary["orphan_sweep"] = await self._steps.run(
                "evidence clip orphan sweep", run_evidence_orphan_sweep(**arguments)
            )
        return summary

    async def _sweep_snippet_orphans_when_due(self, *, now_ns: int, dry_run: bool) -> dict[str, Any] | None:
        if not _interval_elapsed(
            self._last_snippet_orphan_sweep_ns, now_ns, self._settings.snippet_orphan_sweep_interval_seconds
        ):
            return None
        if not dry_run:
            self._last_snippet_orphan_sweep_ns = now_ns
        return await self._steps.run("snippet orphan sweep", self._sweep_snippet_orphans(now_ns=now_ns, dry_run=dry_run))

    async def _sweep_snippet_orphans(self, *, now_ns: int, dry_run: bool) -> dict[str, Any]:
        sweep = await run_snippet_orphan_sweep(
            settings=self._settings, storage=self._storage, now_ns=now_ns, dry_run=dry_run
        )
        return sweep.as_summary()

    async def _delete_old_transcripts(self, *, now_ns: int, dry_run: bool) -> int:
        if dry_run:
            return 0
        cutoff_ns = now_ns - int(self._settings.transcript_retention_seconds * 1_000_000_000)
        audio_paths = await self._storage.delete_transcripts_older_than(cutoff_ns)
        await asyncio.to_thread(_unlink_transcript_audio, audio_paths)
        return len(audio_paths)

    async def run_full_cleanup(self, *, dry_run: bool = False) -> dict[str, Any]:
        if self._storage is not None:
            with contextlib.suppress(Exception):
                await self._storage.close()
        db_path = self._settings.db_path
        # Before the database goes: its rows say what each capture folder is.
        captures_summary = await asyncio.to_thread(
            remove_expired_capture_entries,
            settings=self._settings,
            capture_root_dir=DEFAULT_CAPTURE_WORK_DIR,
            now_ns=time.time_ns(),
            dry_run=dry_run,
        )
        # SQLite runs in WAL mode (`PRAGMA journal_mode=WAL`), so the database is
        # three files on disk. Unlinking only the main file leaves `-wal`/`-shm`
        # behind for whatever opens the path next, which is not what "full
        # cleanup" promises. Remove the whole set.
        db_files = list(
            await asyncio.gather(
                *[
                    remove_path_async(candidate, dry_run=dry_run)
                    for candidate in _sqlite_database_paths(db_path)
                ]
            )
        )
        db_removed = bool(db_files[0]["removed"])
        (
            snippet_summary,
            speech_summary,
            artifact_summary,
            training_dataset_summary,
            spool_summary,
            raw_recording_summary,
            effector_snapshot_summary,
            evidence_summary,
            cache_summaries,
        ) = await asyncio.gather(
            remove_tree_async(self._settings.snippet_dir, dry_run=dry_run),
            remove_tree_async(self._settings.speech_audio_dir, dry_run=dry_run),
            # Also every calibration bundle: CalibrationPipeline promotes each
            # into ``<large_artifact_dir>/<session_id>_calibration``.
            remove_tree_async(self._settings.large_artifact_dir, dry_run=dry_run),
            remove_tree_async(self._settings.training_dataset_dir, dry_run=dry_run),
            remove_tree_async(self._settings.ingest_spool_dir, dry_run=dry_run),
            remove_tree_async(self._settings.object_recording_raw_root_dir, dry_run=dry_run),
            remove_tree_async(self._settings.effector_snapshot_dir, dry_run=dry_run),
            remove_tree_async(self._settings.evidence_clip_dir, dry_run=dry_run),
            remove_known_runtime_cache_paths(dry_run=dry_run),
        )
        return {
            "mode": "full",
            "dry_run": dry_run,
            # The configured path is usually relative ("data/minimappr.db"), so a
            # cleanup run from the wrong working directory silently targets a
            # database that does not exist. Report what was actually resolved.
            "db_path": str(_resolved(db_path)),
            "db_removed": db_removed,
            "db_files": db_files,
            "snippet_dir": snippet_summary,
            "speech_audio_dir": speech_summary,
            "artifact_dir": artifact_summary,
            "training_dataset_dir": training_dataset_summary,
            "spool_dir": spool_summary,
            "recording_raw_root_dir": raw_recording_summary,
            "effector_snapshot_dir": effector_snapshot_summary,
            "evidence_clip_dir": evidence_summary,
            "cache_paths": cache_summaries,
            "captures_dir": captures_summary,
        }

    async def _maintain_sqlite(self, now_ns: int) -> Any:
        summary = await self._storage.run_sqlite_maintenance()
        self._last_sqlite_maintenance_ns = now_ns
        return summary

    def _sqlite_maintenance_due(self, now_ns: int, *, force: bool) -> bool:
        return force or _interval_elapsed(
            self._last_sqlite_maintenance_ns, now_ns, self._settings.sqlite_maintenance_interval_seconds
        )


def _interval_elapsed(last_run_ns: int | None, now_ns: int, interval_seconds: float) -> bool:
    return last_run_ns is None or now_ns - last_run_ns >= int(interval_seconds * 1_000_000_000)


def _unlink_transcript_audio(audio_paths: list[str]) -> None:
    for audio_path in audio_paths:
        with contextlib.suppress(OSError):
            Path(audio_path).unlink(missing_ok=True)


def _sqlite_database_paths(db_path: Path) -> tuple[Path, ...]:
    """The main database file first, then its journal sidecars."""
    return (
        db_path,
        *(db_path.with_name(f"{db_path.name}{suffix}") for suffix in ("-wal", "-shm", "-journal")),
    )


def _resolved(path: Path) -> Path:
    with contextlib.suppress(OSError):
        return path.resolve()
    return path.absolute()
