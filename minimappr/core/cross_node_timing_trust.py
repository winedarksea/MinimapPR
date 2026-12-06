"""Which sensors' packet times may be compared across nodes (both ingest paths).

Owner decision (2026-12-05): a FREE_RUNNING node whose clock is skewed from
server wallclock by more than ``MAX_TRUSTED_NODE_CLOCK_SKEW_NS`` has no usable
common timebase with any other node, so every cross-node TDOA pair it is part
of is excluded. Its intra-node pairs stay: one clock cancels inside a pair, so
its own bearing and amplitude ratios are still sound. Frames Python re-times
to server receipt (``ingest._buffer_timestamps_for_frame``) are a subset of
this condition (they additionally need the ``gps_optional`` capability).

This is the one exclusion the clock policy makes; everything else is widened,
never dropped (``core/pair_timing_uncertainty.py``). The sidecar applies the
same rule in ``dsp_solve_pair_admission.rs`` (``CrossNodeClockUntrusted``)
with ``max_trusted_node_clock_skew_seconds``, whose default this mirrors.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from minimappr.core.pair_timing_uncertainty import sensors_spanning_two_nodes
from minimappr.models import TimeQuality

# Sidecar `max_trusted_node_clock_skew_seconds` default (300 s): beyond it a
# FREE_RUNNING clock is treated as never having been set.
MAX_TRUSTED_NODE_CLOCK_SKEW_NS = 300_000_000_000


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

    A same-node pair (or one whose node membership is unknown) is always
    admitted; a cross-node pair is refused when either sensor's node clock is
    untrusted for cross-node timing.
    """
    if not cross_node_untrusted_sensor_ids:
        return True
    if not sensors_spanning_two_nodes(sensor_a, sensor_b, sensor_node_ids):
        return True
    return sensor_a not in cross_node_untrusted_sensor_ids and sensor_b not in cross_node_untrusted_sensor_ids
