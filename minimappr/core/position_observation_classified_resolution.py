"""How a classified solve's ledger entry resolves to a track (plan P5).

Split from ``position_observation_pipeline.py`` (file size): the per-state
rules a classification applies once its solve's entry lock is held, and the
rule for a solve whose entry was already evicted. The pipeline supplies the
ledger, metrics, recorder and the position-apply helpers these call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from minimappr.core.position_observation_solve_ledger import SolveLedgerState, _SolveLedgerEntry

if TYPE_CHECKING:
    from minimappr.models import TrackState


class ClassifiedSolveResolutionMixin:
    """Mixed into ``PositionObservationPipeline``; relies on its ledger state and helpers."""

    async def _resolve_classified_entry(
        self, tracker: Any, entry: _SolveLedgerEntry, classified_update_kwargs: dict[str, Any], abstention: bool
    ) -> "TrackState | None":
        """Caller holds ``entry.lock``."""
        metrics = self._metrics_provider()
        sensor_count = int(classified_update_kwargs.get("sensor_count", 1))
        if entry.state is SolveLedgerState.HELD_FOR_LABEL:
            if abstention:
                self._drop_held_entry(entry)
                return None
            entry.cancel_held_deadline()
            track = await tracker.apply_held_position_with_label(
                entry.observation, gating_track_id=entry.track_id, classified_update_kwargs=classified_update_kwargs
            )
            if track is None:
                # Resolved without a track (an untracked label category): no later
                # release may apply the fix geometry-only onto the perched track.
                self._drop_held_entry(entry)
                return None
            metrics.position_observations_held_applied_with_label += 1
            self.trajectory_recorder.record_applied_solve(observation=entry.observation, track_id=track.id)
            return track
        if entry.state is SolveLedgerState.APPLIED:
            if not abstention:
                metrics.position_observation_labels_attached += 1
                return await tracker.attach_classification_to_observed_track(
                    observed_track_id=entry.track_id, classified_update_kwargs=classified_update_kwargs
                )
            if entry.started_track and await self._retract_untouched_provisional_track(tracker, entry.track_id):
                return None
            return await tracker.refresh_observed_track_recency(
                observed_track_id=entry.track_id, sensor_count=sensor_count
            )
        if entry.state is SolveLedgerState.HELD_DROPPED:
            return None
        if abstention:
            # The position never reached the tracker and the label says nothing:
            # the geometry-only step (hold rule included), never a new track.
            outcome = await self._apply_position_or_record_failure(entry, may_start_track=False, hold_for_label=True)
            if outcome is None:
                return None
            self._record_position_outcome(entry, outcome)
            if entry.state is SolveLedgerState.HELD_FOR_LABEL:
                self._drop_held_entry(entry)
                return None
            return tracker.observed_track(entry.track_id) if entry.state is SolveLedgerState.APPLIED else None
        if not self._classification_may_start_track(entry.observation):
            return None
        metrics.position_observation_classified_updates += 1
        track = await tracker.update_with_classification(**classified_update_kwargs)
        if track is not None:  # the label-aware update put this solve's position on the track
            self.trajectory_recorder.record_applied_solve(observation=entry.observation, track_id=track.id)
        return track

    async def _classify_evicted_solve(
        self, tracker: Any, solve_id: str, classified_update_kwargs: dict[str, Any], abstention: bool
    ) -> "TrackState | None":
        """The solve's ledger entry is gone; its memory still says where its position went."""
        metrics = self._metrics_provider()
        observed_track_id = self._evicted_solve_tracks[solve_id]
        if observed_track_id is None:
            if abstention or solve_id in self._evicted_solves_denied_track_start:
                # Same rule as a live entry: a denied family's label never starts a track.
                return None
            metrics.position_observation_classified_updates += 1
            track = await tracker.update_with_classification(**classified_update_kwargs)
        elif abstention:
            return await tracker.refresh_observed_track_recency(
                observed_track_id=observed_track_id, sensor_count=int(classified_update_kwargs.get("sensor_count", 1))
            )
        else:
            metrics.position_observation_labels_attached += 1
            track = await tracker.attach_classification_to_observed_track(
                observed_track_id=observed_track_id, classified_update_kwargs=classified_update_kwargs
            )
        if track is not None and solve_id in self._evicted_solve_tracks:
            self._evicted_solve_tracks[solve_id] = track.id
        return track
