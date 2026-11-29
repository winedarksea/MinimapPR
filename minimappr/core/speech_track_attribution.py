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

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from minimappr.core.speech_config import SpeechConfig
from minimappr.core.speech_contracts import AttributionTier, SpeechUtterance, TrackAttribution
from minimappr.core.speech_node_array_geometry import (
    SpeechNodeArrayGeometry,
    SpeechNodeGeometryUnavailableError,
)
from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
from minimappr.core.speech_track_activity_sources import (
    SpeechTrackActivityCandidate,
    SpeechTrackActivitySource,
    merged_label_category,
)
from minimappr.object_render.types import ActivityInterval

Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class SpeechTrackAttributionConfig:
    """``speech_attributable_label_categories``: taxonomy categories that can carry speech
    (``core/taxonomy.py`` maps speech/voice labels to ``human``; ``speech``/``person`` are
    used by other classifiers and the simulator). ``unknown`` is included because an
    unclassified track may be the talker; a track with no category at all is treated the same."""

    speech_attributable_label_categories: frozenset[str] = frozenset({"speech", "human", "person", "unknown"})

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


def _merge_candidates(candidates: Sequence[SpeechTrackActivityCandidate]) -> list[_MergedTrackActivity]:
    """Union per track. Geometry comes from the first candidate (source order:
    most time-accurate first) that has any: a stored point that says "range
    unobserved" must not be overridden by the live track's "now" position,
    which carries no range-observability information."""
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
        zone_matcher: Any,
        coordinate_frame_getter: Callable[[], Any],
        speech_config_provider: Callable[[], SpeechConfig],
        config: SpeechTrackAttributionConfig = SpeechTrackAttributionConfig(),
    ) -> None:
        self._config = config
        self._activity_sources = tuple(activity_sources)
        self._node_geometry_provider = node_geometry_provider
        self._node_only_attributor = node_only_attributor
        self._zone_matcher = zone_matcher
        self._coordinate_frame_getter = coordinate_frame_getter
        self._speech_config_provider = speech_config_provider
        self._counters: Counter[str] = Counter()

    async def attribute(self, utterance: SpeechUtterance) -> TrackAttribution:
        """C3 single-attribution form: the strongest-overlap attribution."""
        return (await self.attribute_all(utterance)).attributions[0]

    async def attribute_all(self, utterance: SpeechUtterance) -> SpeechTrackAttributionSet:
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
        node_attribution = await self._node_only_attributor.attribute(utterance)
        geometry = await self._node_geometry(utterance) if qualifying or sub_threshold or non_speech else None
        sub_threshold_attributions = tuple(
            [await self._attribution_for_track(activity, fraction, node_attribution, geometry) for fraction, activity in sub_threshold]
        )
        non_speech_attributions = tuple(
            [await self._attribution_for_track(activity, fraction, node_attribution, geometry) for fraction, activity in non_speech]
        )
        intervals_by_track_id = {
            activity.track_id: activity.intervals for _, activity in (*qualifying, *sub_threshold, *non_speech)
        }
        if not qualifying:
            self._counters[f"tier_{AttributionTier.NODE_ONLY.value}_no_track"] += 1
            return SpeechTrackAttributionSet(
                utterance_id=utterance.utterance_id,
                attributions=(node_attribution,),
                activity_intervals_by_track_id=intervals_by_track_id,
                sub_threshold_attributions=sub_threshold_attributions,
                non_speech_interferer_attributions=non_speech_attributions,
            )
        attributions = []
        for fraction, activity in qualifying:
            attribution = await self._attribution_for_track(activity, fraction, node_attribution, geometry)
            self._counters[f"tier_{attribution.tier.value}"] += 1
            attributions.append(attribution)
        return SpeechTrackAttributionSet(
            utterance_id=utterance.utterance_id,
            attributions=tuple(attributions),
            activity_intervals_by_track_id=intervals_by_track_id,
            sub_threshold_attributions=sub_threshold_attributions,
            non_speech_interferer_attributions=non_speech_attributions,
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
    ) -> TrackAttribution:
        if activity.position_site_m is not None:
            bearing = self._bearing_to(geometry, activity.position_site_m)
            node_geo = self._coordinate_frame_getter().local_to_geo(activity.position_site_m)
            zone_ids = await self._zone_matcher.match_geo_point(lat=node_geo.lat, lon=node_geo.lon)
            return TrackAttribution(
                tier=AttributionTier.TRACK_POSITION,
                track_id=activity.track_id,
                zone_ids=tuple(zone_ids),
                position_m=activity.position_site_m,
                bearing_azimuth_deg=bearing[0] if bearing else None,
                bearing_elevation_deg=bearing[1] if bearing else None,
                overlap_fraction=overlap_fraction,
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
        )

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

    return TrackOverlapSpeechTrackAttributor(
        activity_sources=(
            StoredTrackActivitySource(trajectory_query=StorageSourceTrajectoryQuery(host.storage)),
            LiveTrackManagerActivitySource(track_manager=host.tracker),
        ),
        node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=host.registry),
        node_only_attributor=NodeOnlySpeechTrackAttributor(
            registry=host.registry, coordinate_frame_getter=coordinate_frame_getter, zone_matcher=host.zone_matcher
        ),
        zone_matcher=host.zone_matcher,
        coordinate_frame_getter=coordinate_frame_getter,
        speech_config_provider=host.settings.speech_config,
    )
