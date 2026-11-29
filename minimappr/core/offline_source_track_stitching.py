"""Stitch offline track fragments of one source back together (one node, bearing only).

The step linker (``offline_source_track_linking``) associates span to span with a
fixed angular gate and ends a track after ``max_link_gap_seconds`` of silence. Two
real cases fragment under that rule:

* **moving birds** -- a tanager flying a 10 m arc at 10 m range turns ~17 deg/s,
  ~21 deg per 1.25 s span step, far outside an 8 deg gate;
* **sparse callers** -- a perched bird calling every 10-60 s outlives any link gap
  short enough to keep distinct birds apart in time.

Chains of fragments are merged agglomeratively, cheapest first. Two chains may merge
when none of their fragments overlap in time (two sources heard at once are two
sources) -- they may interleave, so a perched bird's calls re-join around another
bird's -- and every *new* time-adjacency (an earlier fragment of one chain followed by
a later fragment of the other) passes its gate:

* **motion** (gap <= ``motion_max_gap_seconds``): the earlier fragment's last bearing,
  advanced by its chain's azimuth rate (least squares over the chain's recent
  detections), must lie within ``base_gate_deg + slack * gap`` of the later fragment's
  first bearing. ``slack`` is ``max_angular_rate_deg_per_s`` while the chain is too short
  to estimate a rate, then ``estimated_rate_slack_deg_per_s``: a chain known to be
  perched no longer accepts a neighbour 15 deg away half a second later.
* **re-identification** (gap up to ``reidentification_max_gap_seconds``): a perched
  source re-appears within ``reidentification_gate_deg`` of where it was last heard.

The merge cost is the worst ``angle / allowed`` over the new adjacencies. A
counter-singing pair keeps apart: each bird's own re-appearance (near-zero angle)
merges first, after which the chain is known to be perched. A single node cannot tell
two birds at the same bearing apart when they never overlap in time; such pairs merge
(documented limitation of the bearing-only stage).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from minimappr.core.offline_multi_source_localization import OfflineSourceDetection
from minimappr.object_render.listener_frame_trajectories import cartesian_from_polar

NANOSECONDS_PER_SECOND = 1_000_000_000
STITCH_KIND_MOTION = "motion"
STITCH_KIND_REIDENTIFICATION = "reidentification"


@dataclass(frozen=True, slots=True)
class TrackFragmentStitchingConfig:
    """``base_gate_deg``: angular allowance at zero gap (per-detection scatter, as the association gate).
    ``max_angular_rate_deg_per_s``: fastest bearing change accepted from a source whose rate is not yet
    known (a bird flying ~4-5 m/s at ~10-12 m range).
    ``estimated_rate_slack_deg_per_s``: unmodelled rate once a chain's own rate is estimated (turns,
    estimate error): the motion gate then grows by this per second of gap around the prediction.
    ``rate_estimation_min_span_seconds`` / ``rate_estimation_window_seconds``: a rate is fitted to the
    chain's detections within the window before the fragment's end, once they span the minimum.
    ``motion_max_gap_seconds``: gaps up to this are bridged as motion; beyond it the source is assumed
    perched (an unbounded motion gate would swallow every other bearing).
    ``reidentification_gate_deg`` / ``reidentification_max_gap_seconds``: a perched source re-appearing
    within this angle of where it was last heard, after up to this long, is the same source."""

    enabled: bool = True
    base_gate_deg: float = 8.0
    max_angular_rate_deg_per_s: float = 25.0
    estimated_rate_slack_deg_per_s: float = 5.0
    rate_estimation_min_span_seconds: float = 0.5
    rate_estimation_window_seconds: float = 4.0
    motion_max_gap_seconds: float = 2.0
    reidentification_gate_deg: float = 8.0
    reidentification_max_gap_seconds: float = 120.0

    def __post_init__(self) -> None:
        for name in ("base_gate_deg", "reidentification_gate_deg"):
            if not 0.0 < getattr(self, name) < 180.0:
                raise ValueError(f"{name} must be in (0, 180)")
        for name in ("max_angular_rate_deg_per_s", "estimated_rate_slack_deg_per_s", "motion_max_gap_seconds",
                     "rate_estimation_min_span_seconds", "rate_estimation_window_seconds",
                     "reidentification_max_gap_seconds"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0")


@dataclass(frozen=True, slots=True)
class FragmentStitch:
    """One accepted time-adjacency between fragments of two merged chains, in merge order."""

    earlier_fragment_id: str
    later_fragment_id: str
    kind: str
    gap_seconds: float
    angle_deg: float
    allowed_angle_deg: float


GatingAngle = Callable[[np.ndarray, Sequence[float]], float]


def detection_centre_time_ns(detection: OfflineSourceDetection) -> float:
    """The instant a cluster's single direction describes: the mean of its onset-frame centres."""
    return float(np.mean(detection.bearing_times_ns))


@dataclass(frozen=True)
class _Fragment:
    index: int
    detections: tuple[OfflineSourceDetection, ...]  # by centre time
    first_bearing_ns: int
    last_bearing_ns: int

    @classmethod
    def build(cls, index: int, detections: Sequence[OfflineSourceDetection]) -> _Fragment:
        ordered = tuple(sorted(detections, key=detection_centre_time_ns))
        return cls(index, ordered, min(min(d.bearing_times_ns) for d in ordered), max(max(d.bearing_times_ns) for d in ordered))


def _chain_rate_deg_per_s(fragments: Sequence[_Fragment], until_ns: float, config: TrackFragmentStitchingConfig) -> float | None:
    """Azimuth rate fitted to the chain's detections in the window ending at ``until_ns``; None if too short."""
    window_start_ns = until_ns - config.rate_estimation_window_seconds * NANOSECONDS_PER_SECOND
    detections = [d for f in fragments for d in f.detections if window_start_ns <= detection_centre_time_ns(d) <= until_ns]
    if len(detections) < 2:
        return None
    times_s = np.array([detection_centre_time_ns(d) for d in detections]) / NANOSECONDS_PER_SECOND
    if times_s.max() - times_s.min() < config.rate_estimation_min_span_seconds:
        return None
    order = np.argsort(times_s)
    azimuths = np.degrees(np.unwrap(np.radians(np.array([d.azimuth_deg for d in detections])[order])))
    slope = float(np.polyfit(times_s[order] - times_s[order][0], azimuths, 1)[0])
    return float(np.clip(slope, -config.max_angular_rate_deg_per_s, config.max_angular_rate_deg_per_s))


def _adjacency(earlier: _Fragment, earlier_chain: Sequence[_Fragment], later: _Fragment,
               config: TrackFragmentStitchingConfig, gating_angle_deg: GatingAngle) -> tuple[float, float, str, float] | None:
    """``(angle, allowed, kind, gap_s)`` when ``later`` may follow ``earlier``, else None."""
    last, first = earlier.detections[-1], later.detections[0]
    last_ns = detection_centre_time_ns(last)
    gap_s = (detection_centre_time_ns(first) - last_ns) / NANOSECONDS_PER_SECOND
    if gap_s <= config.motion_max_gap_seconds:
        rate = _chain_rate_deg_per_s(earlier_chain, last_ns, config)
        slack = config.max_angular_rate_deg_per_s if rate is None else config.estimated_rate_slack_deg_per_s
        predicted = cartesian_from_polar(last.azimuth_deg + (rate or 0.0) * gap_s, last.elevation_deg, 1.0)
        allowed = config.base_gate_deg + slack * max(0.0, gap_s)
        kind = STITCH_KIND_MOTION
    elif gap_s <= config.reidentification_max_gap_seconds:
        predicted = np.asarray(last.direction_node_local, dtype=np.float64)
        allowed = config.reidentification_gate_deg
        kind = STITCH_KIND_REIDENTIFICATION
    else:
        return None
    angle = gating_angle_deg(predicted, first.direction_node_local)
    return (angle, allowed, kind, gap_s) if angle <= allowed else None


def _merge_evaluation(first_chain: list[_Fragment], second_chain: list[_Fragment], config: TrackFragmentStitchingConfig,
                      gating_angle_deg: GatingAngle) -> tuple[float, list[tuple[_Fragment, _Fragment, tuple]]] | None:
    """Worst ``angle / allowed`` over the new adjacencies of the interleaved union, or None if any fails."""
    owner = {id(fragment): first_chain for fragment in first_chain} | {id(fragment): second_chain for fragment in second_chain}
    merged = sorted(first_chain + second_chain, key=lambda fragment: fragment.first_bearing_ns)
    links = []
    worst = 0.0
    for earlier, later in zip(merged, merged[1:]):
        if earlier.last_bearing_ns >= later.first_bearing_ns:
            return None
        if owner[id(earlier)] is owner[id(later)]:
            continue
        evaluation = _adjacency(earlier, owner[id(earlier)], later, config, gating_angle_deg)
        if evaluation is None:
            return None
        worst = max(worst, evaluation[0] / evaluation[1])
        links.append((earlier, later, evaluation))
    return worst, links


def stitch_track_fragments(
    fragments: Sequence[Sequence[OfflineSourceDetection]],
    fragment_ids: Sequence[str],
    config: TrackFragmentStitchingConfig,
    gating_angle_deg: GatingAngle,
) -> tuple[list[list[int]], list[FragmentStitch]]:
    """Chains of fragment indices (each in time order, chains ordered by start) and the links made.

    Pair evaluations are cached; after a merge only the merged chain's pairs are recomputed.
    """
    chains: dict[int, list[_Fragment]] = {index: [_Fragment.build(index, fragment)] for index, fragment in enumerate(fragments)}
    stitches: list[FragmentStitch] = []
    candidates: dict[tuple[int, int], tuple] = {}

    def evaluate(first: int, second: int) -> None:
        evaluation = _merge_evaluation(chains[first], chains[second], config, gating_angle_deg)
        if evaluation is not None:
            candidates[(first, second)] = evaluation

    if config.enabled:
        keys = sorted(chains)
        for position, first in enumerate(keys):
            for second in keys[position + 1 :]:
                evaluate(first, second)
    while candidates:
        (kept, absorbed), (_, links) = min(candidates.items(), key=lambda item: item[1][0])
        for earlier, later, (angle, allowed, kind, gap_s) in links:
            stitches.append(FragmentStitch(fragment_ids[earlier.index], fragment_ids[later.index], kind, gap_s, angle, allowed))
        chains[kept] = sorted(chains[kept] + chains.pop(absorbed), key=lambda fragment: fragment.first_bearing_ns)
        candidates = {pair: value for pair, value in candidates.items() if kept not in pair and absorbed not in pair}
        for other in chains:
            if other != kept:
                evaluate(min(kept, other), max(kept, other))
    ordered = sorted(chains.values(), key=lambda chain: chain[0].first_bearing_ns)
    return [[fragment.index for fragment in chain] for chain in ordered], stitches
