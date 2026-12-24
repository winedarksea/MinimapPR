"""Speech track attribution (S5, C3 ``SpeechTrackAttributor``).

An utterance (node, voiced span) is matched against the tracks the activity
sources report for that node and span. Each track whose activity covers at
least ``speech_attribution_min_overlap_fraction`` of the voiced span yields one
``TrackAttribution``, with an explicit tier:

* ``track_position`` - the track has a solved position: zones from that
  position, bearing from the node to it (beam steering);
* ``node_bearing``  - only a range-unobserved bearing ray: bearing from the
  node, zones from the node position;
* ``node_only`` (with the track id) - the track overlaps but carries no
  geometry this node can use (or the node geometry is unknown).

A possible talker whose range was not measured also carries ``bearing_zone_evidence``:
where around the node it could be. For a *track* that is the full circle: only a solve
over several arrays puts an unmeasured range on a track, and its ray does not start at
this node. One array's far solve starts no track. It is taken from the recent solves
instead (``speech_untracked_directions.py``) as an ``untracked_direction_attribution``:
no row, but the capture policy judges the sector along it. The sector is built in site
axes, so it holds on a rotated node and without a known orientation. A solve that did
measure its range but is on no attributed track is judged at its position the same way.
Speech that none of this places (``direction_is_unknown`` below) carries the full circle too.

Only tracks whose label category can speak (``SpeechTrackAttributionConfig``:
speech/human/person, or unknown/unlabelled) get rows; an overlapping track of
another category (a piano) becomes a non-speech interferer: no row, but every
row's extractor still steers a null at it.

No overlapping track -> one ``node_only`` attribution without a track
(``NodeOnlySpeechTrackAttributor``). Several overlapping tracks -> one
attribution per track, strongest overlap first; the utterance pipeline writes
one transcript row per attribution, each extracted towards its own track with
the others as interferers (:class:`SpeechTrackAttributionSet`).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from minimappr.core.recent_solve_memory import RecentSolve, RecentSolveMemory
from minimappr.core.speech_bearing_zone_evidence import (
    NodeZoneSurroundings,
    SpeechBearingZoneEvidence,
)
from minimappr.core.speech_config import SpeechCapturePolicyConfig, SpeechConfig
from minimappr.core.speech_contracts import AttributionTier, SpeechUtterance, TrackAttribution
from minimappr.core.speech_current_zone_matcher import CurrentZoneMatcher, SpeechZoneReading
from minimappr.core.speech_node_array_geometry import (
    SpeechNodeArrayGeometry,
    SpeechNodeGeometryUnavailableError,
)
from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
from minimappr.core.speech_track_activity_sources import (
    NANOSECONDS_PER_SECOND,
    UNKNOWN_LABEL_CATEGORY,
    SpeechTrackActivityCandidate,
    SpeechTrackActivitySource,
    merged_label_category,
)
from minimappr.core.speech_untracked_directions import untracked_direction_id, untracked_talker_solves
from minimappr.object_render.types import ActivityInterval

Vector3 = tuple[float, float, float]

# Judging a solve takes ~0.1 ms with 30 zones and awaits nothing; ingest shares the event loop.
SOLVES_PER_EVENT_LOOP_TURN = 25


@dataclass(frozen=True, slots=True)
class SpeechTrackAttributionConfig:
    """``speech_attributable_label_categories``: taxonomy categories that can carry speech
    (``core/taxonomy.py`` maps speech/voice labels to ``human``; ``speech``/``person`` are
    used by other classifiers and the simulator). ``unknown`` is included because an
    unclassified track may be the talker; a track with no category at all is treated the same.
    ``untracked_direction_search_margin_seconds``: solves are sparse, so those up to this far
    outside the voiced span still say where its talker may be."""

    speech_attributable_label_categories: frozenset[str] = frozenset(
        {"speech", "human", "person", UNKNOWN_LABEL_CATEGORY}
    )
    untracked_direction_search_margin_seconds: float = 2.0

    def track_can_carry_speech(self, label_category: str | None) -> bool:
        return label_category is None or label_category in self.speech_attributable_label_categories


@dataclass(frozen=True, slots=True)
class SpeechTrackAttributionSet:
    """Every attribution for one utterance (>= 1), strongest overlap first.

    ``activity_intervals_by_track_id`` is the merged activity of each attributed
    track (audio ns), used by the LCMV extractor's per-source activity gates.
    ``sub_threshold_attributions``: tracks overlapping the voiced span by less
    than the attribution minimum. They get no row, but the capture policy still
    judges them: a skipped (e.g. deny-zone) talker heard in the clip must be
    nulled out of every row or the rows are dropped (privacy).
    """

    utterance_id: str
    attributions: tuple[TrackAttribution, ...]
    activity_intervals_by_track_id: Mapping[str, tuple[ActivityInterval, ...]] = field(default_factory=dict)
    sub_threshold_attributions: tuple[TrackAttribution, ...] = ()
    # Overlapping tracks whose category cannot speak: interferers only (no row, no policy decision).
    non_speech_interferer_attributions: tuple[TrackAttribution, ...] = ()
    # Possible talkers known only from a solve that is on no attributed track: with a position
    # (``track_position``) if it was measured, else with ``bearing_zone_evidence``. No row; the
    # capture policy judges them, and a skipped one must be nulled like any other skipped talker.
    untracked_direction_attributions: tuple[TrackAttribution, ...] = ()

    def __post_init__(self) -> None:
        if not self.attributions:
            raise ValueError("an attribution set holds at least one attribution")


def merge_activity_intervals(intervals: Sequence[ActivityInterval]) -> tuple[ActivityInterval, ...]:
    ordered = sorted(intervals, key=lambda interval: (interval.start_ns, interval.end_ns))
    merged: list[ActivityInterval] = []
    for interval in ordered:
        if merged and interval.start_ns <= merged[-1].end_ns:
            last = merged[-1]
            merged[-1] = ActivityInterval(start_ns=last.start_ns, end_ns=max(last.end_ns, interval.end_ns))
        else:
            merged.append(interval)
    return tuple(merged)


def activity_overlap_fraction(intervals: Sequence[ActivityInterval], *, start_ns: int, end_ns: int) -> float:
    """Share of ``[start_ns, end_ns)`` covered by the union of ``intervals``."""
    if end_ns <= start_ns:
        raise ValueError(f"empty utterance span [{start_ns}, {end_ns})")
    covered_ns = sum(
        max(0, min(interval.end_ns, end_ns) - max(interval.start_ns, start_ns))
        for interval in merge_activity_intervals(intervals)
    )
    return covered_ns / float(end_ns - start_ns)


@dataclass(frozen=True, slots=True)
class _MergedTrackActivity:
    track_id: str
    intervals: tuple[ActivityInterval, ...]
    position_site_m: Vector3 | None
    bearing_ray_point_site_m: Vector3 | None
    label_category: str | None
    range_doubtful: bool


def _merge_candidates(candidates: Sequence[SpeechTrackActivityCandidate]) -> list[_MergedTrackActivity]:
    """Union per track. Geometry comes from the first candidate (source order:
    most time-accurate first) that has any: a stored point is matched to the
    utterance time, the live track's position is "now"."""
    grouped: dict[str, list[SpeechTrackActivityCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.track_id, []).append(candidate)
    merged = []
    for track_id, group in grouped.items():
        with_geometry = next(
            (item for item in group if item.position_site_m is not None or item.bearing_ray_point_site_m is not None), None
        )
        position = with_geometry.position_site_m if with_geometry is not None else None
        ray_point = with_geometry.bearing_ray_point_site_m if with_geometry is not None and position is None else None
        merged.append(
            _MergedTrackActivity(
                track_id=track_id,
                intervals=merge_activity_intervals([interval for item in group for interval in item.activity_intervals]),
                position_site_m=position,
                bearing_ray_point_site_m=ray_point,
                label_category=merged_label_category(item.label_category for item in group),
                range_doubtful=(
                    with_geometry.range_doubtful or position is None
                    if with_geometry is not None
                    else any(item.range_doubtful for item in group)
                ),
            )
        )
    return merged


class TrackOverlapSpeechTrackAttributor:
    def __init__(
        self,
        *,
        activity_sources: Sequence[SpeechTrackActivitySource],
        node_geometry_provider: Any,
        node_only_attributor: NodeOnlySpeechTrackAttributor,
        zone_matcher: CurrentZoneMatcher,
        coordinate_frame_getter: Callable[[], Any],
        speech_config_provider: Callable[[], SpeechConfig],
        recent_solves_getter: Callable[[], RecentSolveMemory | None],
        config: SpeechTrackAttributionConfig = SpeechTrackAttributionConfig(),
    ) -> None:
        self._config = config
        self._activity_sources = tuple(activity_sources)
        self._node_geometry_provider = node_geometry_provider
        self._node_only_attributor = node_only_attributor
        self._zone_matcher = zone_matcher
        self._coordinate_frame_getter = coordinate_frame_getter
        self._speech_config_provider = speech_config_provider
        self._recent_solves_getter = recent_solves_getter
        self._counters: Counter[str] = Counter()

    async def attribute(self, utterance: SpeechUtterance) -> TrackAttribution:
        """C3 single-attribution form: the strongest-overlap attribution."""
        return (await self.attribute_all(utterance)).attributions[0]

    async def attribute_all(
        self, utterance: SpeechUtterance, *, capture_policy: SpeechCapturePolicyConfig | None = None
    ) -> SpeechTrackAttributionSet:
        """``capture_policy``: the one the result will be judged with (default: the current one).
        Its range and half-angle shape the bearing sectors."""
        capture_policy = capture_policy or self._speech_config_provider().capture_policy
        start_ns, end_ns = utterance.utterance_start_ns, utterance.utterance_end_ns
        candidates: list[SpeechTrackActivityCandidate] = []
        for source in self._activity_sources:
            found = await source.candidates(node_id=utterance.node_id, start_ns=start_ns, end_ns=end_ns)
            self._counters[f"candidates_from_{source.source_name}"] += len(found)
            candidates.extend(found)
        min_fraction = self._speech_config_provider().attribution_min_overlap_fraction
        qualifying: list[tuple[float, _MergedTrackActivity]] = []
        sub_threshold: list[tuple[float, _MergedTrackActivity]] = []
        non_speech: list[tuple[float, _MergedTrackActivity]] = []
        for activity in _merge_candidates(candidates):
            fraction = activity_overlap_fraction(activity.intervals, start_ns=start_ns, end_ns=end_ns)
            if fraction > 0.0 and not self._config.track_can_carry_speech(activity.label_category):
                self._counters[f"tracks_excluded_label_category_{activity.label_category}"] += 1
                non_speech.append((fraction, activity))
            elif fraction >= min_fraction:
                qualifying.append((fraction, activity))
            elif fraction > 0.0:
                self._counters["tracks_below_min_overlap"] += 1
                sub_threshold.append((fraction, activity))
        qualifying.sort(key=lambda item: (-item[0], item[1].track_id))
        sub_threshold.sort(key=lambda item: (-item[0], item[1].track_id))
        non_speech.sort(key=lambda item: (-item[0], item[1].track_id))
        zones = await self._zone_matcher.read()
        node_attribution = await self._node_only_attributor.attribute(utterance, zone_matcher=zones)
        activities = [activity for _, activity in (*qualifying, *sub_threshold, *non_speech)]
        # Nothing but the zone rules uses these solves.
        untracked_solves = self._untracked_talker_solves(utterance, activities) if capture_policy.depends_on_position else []
        geometry = await self._node_geometry(utterance) if activities or untracked_solves else None
        direction_is_unknown = (
            capture_policy.zones_restrict_capture
            and node_attribution.position_m is not None
            and not untracked_solves
            # A brief track or a bird does not count: the speech, or most of it, is not theirs.
            and not any(activity.range_doubtful or activity.position_site_m is not None for _, activity in qualifying)
        )
        surroundings = None
        if direction_is_unknown or untracked_solves or any(activity.range_doubtful for activity in activities):
            surroundings = self._node_zone_surroundings(node_attribution, geometry, zones, capture_policy)

        async def attributions_for(ranked: list[tuple[float, _MergedTrackActivity]]) -> tuple[TrackAttribution, ...]:
            return tuple(
                [
                    await self._attribution_for_track(activity, fraction, node_attribution, geometry, surroundings, zones)
                    for fraction, activity in ranked
                ]
            )

        sub_threshold_attributions = await attributions_for(sub_threshold)
        non_speech_attributions = await attributions_for(non_speech)
        untracked_direction_attributions = []
        for count, solve in enumerate(untracked_solves, start=1):
            untracked_direction_attributions.append(
                await self._attribution_for_untracked_solve(solve, node_attribution, geometry, surroundings, zones)
            )
            if count % SOLVES_PER_EVENT_LOOP_TURN == 0:
                await asyncio.sleep(0)
        intervals_by_track_id = {
            activity.track_id: activity.intervals for _, activity in (*qualifying, *sub_threshold, *non_speech)
        }
        attributions = await attributions_for(qualifying)
        if attributions:
            self._counters.update(f"tier_{attribution.tier.value}" for attribution in attributions)
        else:
            self._counters[f"tier_{AttributionTier.NODE_ONLY.value}_no_track"] += 1
            attributions = (node_attribution,)
        if direction_is_unknown:
            self._counters["utterances_without_direction"] += 1
            anywhere = replace(self._counted(surroundings.evidence_all_around()), utterance_has_direction=False)
            attributions = tuple(replace(attribution, bearing_zone_evidence=anywhere) for attribution in attributions)
        return SpeechTrackAttributionSet(
            utterance_id=utterance.utterance_id,
            attributions=attributions,
            activity_intervals_by_track_id=intervals_by_track_id,
            sub_threshold_attributions=sub_threshold_attributions,
            non_speech_interferer_attributions=non_speech_attributions,
            untracked_direction_attributions=tuple(untracked_direction_attributions),
        )

    def _untracked_talker_solves(
        self, utterance: SpeechUtterance, activities: Sequence[_MergedTrackActivity]
    ) -> list[RecentSolve]:
        recent_solves = self._recent_solves_getter()
        if recent_solves is None:
            return []
        solves = recent_solves.solves_near(
            start_ns=utterance.utterance_start_ns,
            end_ns=utterance.utterance_end_ns,
            margin_ns=int(self._config.untracked_direction_search_margin_seconds * NANOSECONDS_PER_SECOND),
        )
        return untracked_talker_solves(
            solves,
            node_id=utterance.node_id,
            node_sensor_ids=utterance.sensor_ids,
            attributed_track_can_speak={
                activity.track_id: self._config.track_can_carry_speech(activity.label_category)
                for activity in activities
                # A track nothing is known about does not stand for its solves.
                if activity.range_doubtful or activity.position_site_m is not None
            },
            speech_label_categories=self._config.speech_attributable_label_categories,
            unknown_label_category=UNKNOWN_LABEL_CATEGORY,
        )

    async def _node_geometry(self, utterance: SpeechUtterance) -> SpeechNodeArrayGeometry | None:
        try:
            return await self._node_geometry_provider.geometry_for(utterance.node_id, utterance.sensor_ids)
        except SpeechNodeGeometryUnavailableError:
            # Explicit, not hidden: without geometry no bearing exists, and the
            # tier below says so (track_position without bearing / node_only).
            self._counters["node_geometry_unavailable"] += 1
            return None

    async def _attribution_for_track(
        self,
        activity: _MergedTrackActivity,
        overlap_fraction: float,
        node_attribution: TrackAttribution,
        geometry: SpeechNodeArrayGeometry | None,
        surroundings: NodeZoneSurroundings | None,
        zones: SpeechZoneReading,
    ) -> TrackAttribution:
        zone_evidence = None
        # A bird of unknown range is no reason to drop speech; a talker might be in any zone nearby.
        if activity.range_doubtful and self._config.track_can_carry_speech(activity.label_category):
            zone_evidence = self._counted(surroundings.evidence_all_around())
        if activity.position_site_m is not None:
            return await self._attribution_at_position(
                activity.track_id, activity.position_site_m, geometry, zones,
                overlap_fraction=overlap_fraction, zone_evidence=zone_evidence,
            )
        bearing = self._bearing_to(geometry, activity.bearing_ray_point_site_m) if activity.bearing_ray_point_site_m else None
        tier = AttributionTier.NODE_BEARING if bearing is not None else AttributionTier.NODE_ONLY
        return TrackAttribution(
            tier=tier,
            track_id=activity.track_id,
            zone_ids=node_attribution.zone_ids,
            position_m=node_attribution.position_m,
            bearing_azimuth_deg=bearing[0] if bearing else None,
            bearing_elevation_deg=bearing[1] if bearing else None,
            overlap_fraction=overlap_fraction,
            bearing_zone_evidence=zone_evidence,
        )

    async def _attribution_at_position(
        self,
        track_id: str,
        position_site_m: Vector3,
        geometry: SpeechNodeArrayGeometry | None,
        zones: SpeechZoneReading,
        *,
        overlap_fraction: float | None = None,
        zone_evidence: SpeechBearingZoneEvidence | None = None,
    ) -> TrackAttribution:
        bearing = self._bearing_to(geometry, position_site_m)
        geo = self._coordinate_frame_getter().local_to_geo(position_site_m)
        return TrackAttribution(
            tier=AttributionTier.TRACK_POSITION,
            track_id=track_id,
            zone_ids=tuple(await zones.match_geo_point(lat=geo.lat, lon=geo.lon)),
            position_m=position_site_m,
            bearing_azimuth_deg=bearing[0] if bearing else None,
            bearing_elevation_deg=bearing[1] if bearing else None,
            overlap_fraction=overlap_fraction,
            bearing_zone_evidence=zone_evidence,
        )

    async def _attribution_for_untracked_solve(
        self,
        solve: RecentSolve,
        node_attribution: TrackAttribution,
        geometry: SpeechNodeArrayGeometry | None,
        surroundings: NodeZoneSurroundings,
        zones: SpeechZoneReading,
    ) -> TrackAttribution:
        self._counters["untracked_directions"] += 1
        if solve.range_observed:
            return await self._attribution_at_position(untracked_direction_id(solve), solve.position_m, geometry, zones)
        evidence = self._counted(
            surroundings.evidence_along_ray(ray_origin_site_m=solve.ray_origin_m, ray_point_site_m=solve.position_m)
        )
        bearing = self._bearing_to(geometry, solve.position_m) if evidence.has_direction else None
        return TrackAttribution(
            tier=AttributionTier.NODE_BEARING if bearing is not None else AttributionTier.NODE_ONLY,
            track_id=untracked_direction_id(solve),
            zone_ids=node_attribution.zone_ids,
            position_m=node_attribution.position_m,
            bearing_azimuth_deg=bearing[0] if bearing else None,
            bearing_elevation_deg=bearing[1] if bearing else None,
            bearing_zone_evidence=evidence,
        )

    def _node_zone_surroundings(
        self,
        node_attribution: TrackAttribution,
        geometry: SpeechNodeArrayGeometry | None,
        zones: SpeechZoneReading,
        capture_policy: SpeechCapturePolicyConfig,
    ) -> NodeZoneSurroundings:
        return NodeZoneSurroundings(
            polygons_geo=zones.zone_polygons_geo(),
            node_position_site_m=node_attribution.position_m,
            array_radius_m=(
                float(np.max(np.linalg.norm(geometry.microphone_positions_node_local_m, axis=1))) if geometry is not None else 0.0
            ),
            coordinate_frame=self._coordinate_frame_getter(),
            range_m=capture_policy.bearing_range_m,
            half_angle_deg=capture_policy.bearing_half_angle_deg,
        )

    def _counted(self, evidence: SpeechBearingZoneEvidence) -> SpeechBearingZoneEvidence:
        if evidence.sector is None:
            self._counters["bearing_zone_sector_unplaced"] += 1
        elif not evidence.has_direction:
            self._counters["bearing_zone_sector_full_circle"] += 1
        return evidence

    def _bearing_to(self, geometry: SpeechNodeArrayGeometry | None, position_site_m: Vector3) -> tuple[float, float] | None:
        if geometry is None:
            return None
        try:
            direction = geometry.node_local_direction_of_site_position(position_site_m)
        except ValueError:
            self._counters["track_at_array_centroid"] += 1
            return None
        return direction.azimuth_deg, direction.elevation_deg

    def stats(self) -> dict[str, int]:
        return dict(self._counters)


def build_track_overlap_speech_attributor(host: Any) -> TrackOverlapSpeechTrackAttributor:
    """Production wiring from a ``FusionNode`` (used by ``build_speech_pipeline``).

    Source order = geometry precedence: stored trajectory points are matched to
    the utterance time, the live track position is "now" (seconds later).
    """
    from minimappr.core.source_trajectory_query import StorageSourceTrajectoryQuery
    from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider
    from minimappr.core.speech_track_activity_sources import LiveTrackManagerActivitySource, StoredTrackActivitySource

    def coordinate_frame_getter():
        # FusionNode rebinds its coordinate frame on site-origin changes.
        return host.coordinate_frame

    def recent_solves_getter() -> RecentSolveMemory | None:
        # Per call: FusionNode builds the speech pipeline before its position observation pipeline.
        position_observations = host._position_observations()
        return position_observations.recent_solves if position_observations is not None else None

    zone_matcher = CurrentZoneMatcher(storage=host.storage)
    return TrackOverlapSpeechTrackAttributor(
        activity_sources=(
            StoredTrackActivitySource(trajectory_query=StorageSourceTrajectoryQuery(host.storage)),
            LiveTrackManagerActivitySource(track_manager=host.tracker, recent_solves_getter=recent_solves_getter),
        ),
        node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=host.registry),
        node_only_attributor=NodeOnlySpeechTrackAttributor(
            registry=host.registry, coordinate_frame_getter=coordinate_frame_getter, zone_matcher=zone_matcher
        ),
        zone_matcher=zone_matcher,
        coordinate_frame_getter=coordinate_frame_getter,
        speech_config_provider=host.settings.speech_config,
        recent_solves_getter=recent_solves_getter,
    )
