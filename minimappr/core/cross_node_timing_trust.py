"""Which sensors' packet times may be compared across nodes (both ingest paths).

Owner decision (2026-12-05): a node whose clock claims no discipline
(FREE_RUNNING) and is skewed from server wallclock by more than
``MAX_TRUSTED_NODE_CLOCK_SKEW_NS`` has no usable common timebase with any
other node, so every cross-node TDOA pair it is part of is excluded. Its
intra-node pairs stay: one clock cancels inside a pair, so its own bearing and
amplitude ratios are still sound. Frames Python re-times to server receipt
(``ingest._buffer_timestamps_for_frame``) are a subset of this condition (they
additionally need the ``gps_optional`` capability).

A node whose buffer's timeline residual is over the hard limit is refused the
same way (C3, ``core/node_clock_trust.py``; the sidecar's
``TimelineResidualOverLimit``) unless ``localization_clock_pair_weighting_enabled``
keeps it at its residual's weight. The registry hands both as one
``CrossNodeExcludedSensorIds`` set that remembers the residual-gated subset, so
a refused pair is counted under one reason, residual first as in the sidecar
(``cross_node_pairs_residual_gated_excluded``, else
``cross_node_pairs_untrusted_clock_excluded``). Everything else is widened,
never dropped (``core/pair_timing_uncertainty.py``). The sidecar applies the
same rule in ``dsp_solve_pair_admission.rs`` (``CrossNodeClockUntrusted``).
The threshold is one named constant on each side and must match:
``MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS`` in ``dsp_preprocess.rs``
(``tests/test_cross_node_timing_trust.py`` pins the two).

A frame with no reported class: Python reads it as FREE_RUNNING (``AudioFrame``
default), the sidecar as ``Unknown``; the sidecar's rule therefore covers both
``FreeRunning`` and ``Unknown``, so the trust decision agrees. (Their
uncertainty defaults still differ: FREE_RUNNING 50 ms here, unknown 5 ms there.)

"Server receipt" is the wall clock at ingest, except in a bundle replay, which
anchors it to the recorded timeline (``sim/replay.py``) so a replay reaches the
live capture's decision.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, TypeVar

from minimappr.core.sample_timeline_mapping import NANOSECONDS_PER_SECOND
from minimappr.models import TimeQuality

SignalT = TypeVar("SignalT")

# Beyond it a FREE_RUNNING clock is treated as never having been set. Must
# equal the sidecar's MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS (dsp_preprocess.rs).
MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS = 300
MAX_TRUSTED_NODE_CLOCK_SKEW_NS = MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS * NANOSECONDS_PER_SECOND


class CrossNodeExcludedSensorIds(frozenset):
    """Sensors whose cross-node pairs are refused (a plain frozenset to every
    admission check), plus which of them were refused for a timeline residual
    over the hard limit rather than an untrusted clock, for the counters."""

    residual_gated_sensor_ids: frozenset[str]

    def __new__(cls, skew_untrusted_sensor_ids: Iterable[str], residual_gated_sensor_ids: Iterable[str]):
        residual_gated = frozenset(residual_gated_sensor_ids)
        excluded = super().__new__(cls, frozenset(skew_untrusted_sensor_ids) | residual_gated)
        excluded.residual_gated_sensor_ids = residual_gated
        return excluded

    def restricted_to(self, sensor_ids: Iterable[str]) -> "CrossNodeExcludedSensorIds":
        """``intersection`` that keeps the reasons (a set operation returns a plain frozenset)."""
        kept = frozenset(sensor_ids)
        return CrossNodeExcludedSensorIds(
            (self - self.residual_gated_sensor_ids) & kept, self.residual_gated_sensor_ids & kept
        )


def restrict_cross_node_excluded_sensor_ids(excluded: frozenset[str], sensor_ids: Iterable[str]) -> frozenset[str]:
    if isinstance(excluded, CrossNodeExcludedSensorIds):
        return excluded.restricted_to(sensor_ids)
    return excluded.intersection(sensor_ids)


def refusal_is_residual_gated(sensor_a: str, sensor_b: str, excluded: Collection[str] | None) -> bool:
    """A refused pair's reason: the residual gate when either sensor is
    residual-gated (the sidecar checks it before the untrusted clock)."""
    residual_gated = getattr(excluded, "residual_gated_sensor_ids", frozenset())
    return sensor_a in residual_gated or sensor_b in residual_gated


def node_clock_skew_exceeds_trust(frame_start_time_ns: int, server_received_ns: int) -> bool:
    return abs(frame_start_time_ns - server_received_ns) > MAX_TRUSTED_NODE_CLOCK_SKEW_NS


def cross_node_timing_untrusted(*, time_quality: Any, frame_start_time_ns: int, server_received_ns: int) -> bool:
    """True when this frame's packet time cannot be compared with another node's."""
    time_quality_value = str(getattr(time_quality, "value", time_quality))
    return time_quality_value == TimeQuality.FREE_RUNNING.value and node_clock_skew_exceeds_trust(
        frame_start_time_ns, server_received_ns
    )


def cross_node_pair_admitted(
    sensor_a: str,
    sensor_b: str,
    *,
    sensor_node_ids: Mapping[str, str] | None,
    cross_node_untrusted_sensor_ids: Collection[str] | None,
) -> bool:
    """Pair admission shared by every Python TDOA pair builder.

    A same-node pair is always admitted; a cross-node pair is refused when
    either sensor's node clock is untrusted for cross-node timing. Fails
    closed: with untrusted sensors named, a pair whose node membership is not
    known cannot be shown to be intra-node, so the caller must supply both
    sensors' nodes (``ValueError`` otherwise). With none named every pair is
    admitted, node ids or not.
    """
    if not cross_node_untrusted_sensor_ids:
        return True
    if sensor_a not in cross_node_untrusted_sensor_ids and sensor_b not in cross_node_untrusted_sensor_ids:
        return True
    node_a = sensor_node_ids.get(sensor_a) if sensor_node_ids is not None else None
    node_b = sensor_node_ids.get(sensor_b) if sensor_node_ids is not None else None
    if node_a is None or node_b is None:
        raise ValueError(f"cross-node trust needs the nodes of {sensor_a!r} and {sensor_b!r}")
    return node_a == node_b


def refused_cross_node_pairs(
    reference_sensor_ids: Iterable[str],
    sensor_ids: Iterable[str],
    sensor_node_ids: Mapping[str, str] | None,
    cross_node_untrusted_sensor_ids: Collection[str] | None,
) -> set[frozenset[str]]:
    """Distinct (reference, sensor) pairs the admission refuses, for funnel counters."""
    sensor_ids = list(sensor_ids)
    return {
        frozenset((reference, sensor_id))
        for reference in set(reference_sensor_ids)
        for sensor_id in sensor_ids
        if sensor_id != reference
        and not cross_node_pair_admitted(
            reference,
            sensor_id,
            sensor_node_ids=sensor_node_ids,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        )
    }


def admitted_partner_signals(
    node_sensor_ids: Sequence[str],
    signals: Mapping[str, SignalT],
    sensor_node_ids: Mapping[str, str] | None,
    cross_node_untrusted_sensor_ids: Collection[str] | None,
) -> dict[str, SignalT]:
    """The signals one node's sensors may pair with (onset frames correlate a
    node's reference sensor against these). Trust is per node, so any of the
    node's sensors decides for all of them."""
    representative = node_sensor_ids[0]
    return {
        sensor_id: signal
        for sensor_id, signal in signals.items()
        if sensor_id == representative
        or cross_node_pair_admitted(
            representative,
            sensor_id,
            sensor_node_ids=sensor_node_ids,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        )
    }


def trusted_reference_sensor(
    sensor_ids: Sequence[str],
    sensor_energies: Mapping[str, float],
    admitted_pairs: Iterable[tuple[str, str]],
    cross_node_untrusted_sensor_ids: Collection[str] | None,
) -> str:
    """Reference sensor: the loudest of the group with the most usable pairs.

    Sensors are grouped by the admitted pairs between them; a reference can
    only use pairs inside its own group. The group with the most admitted
    pairs wins (an untrusted node's own array is still sound, and a trusted
    singleton has nothing to pair with), then on a tie the group with no
    untrusted sensor, then the louder. With every pair admitted this is the
    loudest sensor. Callers guarantee at least one sensor (every solve path
    checks its minimum sensor count first).
    """
    if not sensor_ids:
        raise ValueError("a reference sensor needs at least one sensor")
    admitted_pairs = list(admitted_pairs)
    parent = {sensor_id: sensor_id for sensor_id in sensor_ids}

    def root(sensor_id: str) -> str:
        while parent[sensor_id] != sensor_id:
            parent[sensor_id] = parent[parent[sensor_id]]
            sensor_id = parent[sensor_id]
        return sensor_id

    for sensor_a, sensor_b in admitted_pairs:
        if sensor_a in parent and sensor_b in parent:
            parent[root(sensor_a)] = root(sensor_b)
    groups: dict[str, list[str]] = {}
    for sensor_id in sensor_ids:
        groups.setdefault(root(sensor_id), []).append(sensor_id)
    untrusted = cross_node_untrusted_sensor_ids or ()
    pair_count_by_group: dict[str, int] = {}
    for pair in {frozenset(pair) for pair in admitted_pairs if pair[0] in parent and pair[1] in parent}:
        group_root = root(next(iter(pair)))
        pair_count_by_group[group_root] = pair_count_by_group.get(group_root, 0) + 1

    def group_rank(group: list[str]) -> tuple[int, bool, float]:
        trusted = not any(sensor_id in untrusted for sensor_id in group)
        usable_pair_count = pair_count_by_group.get(root(group[0]), 0)
        return usable_pair_count, trusted, max(sensor_energies[sensor_id] for sensor_id in group)

    best_group = max(groups.values(), key=group_rank)
    return max(best_group, key=lambda sensor_id: sensor_energies[sensor_id])


def admitted_pairs_among(
    sensor_ids: Sequence[str],
    sensor_node_ids: Mapping[str, str] | None,
    cross_node_untrusted_sensor_ids: Collection[str] | None,
) -> list[tuple[str, str]]:
    return [
        (sensor_a, sensor_b)
        for index, sensor_a in enumerate(sensor_ids)
        for sensor_b in sensor_ids[index + 1 :]
        if cross_node_pair_admitted(
            sensor_a,
            sensor_b,
            sensor_node_ids=sensor_node_ids,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        )
    ]
