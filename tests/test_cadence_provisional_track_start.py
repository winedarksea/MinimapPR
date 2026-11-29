"""Wave 3 review: continuous-source cadence fixes and their 3E clip labels
start tracks only while provisional tracks are visible
(``solve_track_start_policy.PROVISIONAL_TRACK_START_ATTEMPT_KINDS``).

Off (the default), a cadence fix only updates a track and a continuous clip's
label whose fix reached no track starts nothing (consistent with the family's
``may_start_track: false``). On, the operator has asked to see untrusted
tracks, so a cadence fix may start a provisional (hidden, unlabelled) track."""

from __future__ import annotations

from minimappr.config import Settings
from minimappr.core.fusion_node import FusionMetrics
from minimappr.core.localized_render_handoff_hooks import SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER
from minimappr.core.position_observation import position_observation_solve_id
from minimappr.core.position_observation_config import position_observation_config_from_settings
from minimappr.core.solve_track_start_policy import PROVISIONAL_TRACK_START_ATTEMPT_KINDS
from minimappr.core.tracking import TrackManager
from tests.test_position_observation_pipeline import _classified_kwargs, _localized_product, _observe, _pipeline

CADENCE_ATTEMPT_KIND = "continuous_source_cadence"


def _cadence_product(solve_id: str = "cadence-1"):
    return _localized_product(
        candidate_id=f"rust-{solve_id}", position_m=(30.0, 5.0, 17.0), solve_id=solve_id, attempt_kind=CADENCE_ATTEMPT_KIND
    )


def test_provisional_starts_follow_the_visibility_flag() -> None:
    assert position_observation_config_from_settings(Settings()).provisional_track_start_attempt_kinds == frozenset()
    visible = position_observation_config_from_settings(Settings(live_track_provisional_tracks_visible_enabled=True))
    assert visible.provisional_track_start_attempt_kinds == PROVISIONAL_TRACK_START_ATTEMPT_KINDS
    assert CADENCE_ATTEMPT_KIND in PROVISIONAL_TRACK_START_ATTEMPT_KINDS


async def test_a_cadence_fix_starts_no_track_by_default() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics)
    await _observe(pipeline, _cadence_product(), SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    await pipeline.drain()
    assert await tracker.snapshot() == []
    assert metrics.position_observations_track_not_started == 1


async def test_a_cadence_fix_starts_a_provisional_track_when_provisional_tracks_are_visible() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics, live_track_provisional_tracks_visible_enabled=True)
    await _observe(pipeline, _cadence_product(), SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    await pipeline.drain()
    assert await tracker.snapshot() == []
    [track] = await tracker.snapshot(include_hidden=True)
    assert tracker.is_track_hidden(track.id)
    assert metrics.position_observations_applied == 1


async def test_a_continuous_clip_label_whose_fix_reached_no_track_starts_nothing_by_default() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics)
    product = _cadence_product()
    await _observe(pipeline, product, SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    await pipeline.drain()
    track = await pipeline.track_for_classified_solve(
        solve_id=position_observation_solve_id(product),
        classified_update_kwargs=_classified_kwargs((30.0, 5.0, 17.0)),
    )
    assert track is None
    assert await tracker.snapshot(include_hidden=True) == []
    assert metrics.position_observation_classified_updates == 0


async def test_a_continuous_clip_label_labels_the_provisional_track_when_visible() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics, live_track_provisional_tracks_visible_enabled=True)
    product = _cadence_product()
    await _observe(pipeline, product, SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    await pipeline.drain()
    track = await pipeline.track_for_classified_solve(
        solve_id=position_observation_solve_id(product),
        classified_update_kwargs=_classified_kwargs((30.0, 5.0, 17.0)),
    )
    assert track is not None
    assert track.label == "drone"
    assert not tracker.is_track_hidden(track.id)

