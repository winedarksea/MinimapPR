"""The stationary position filter counts GPS fixes, not audio frames.

Every audio frame repeats the node's current fix (62.5 per second), so counting
frames turned "60 bad fixes" into one second and inflated the saved sample count
to millions, after which a real move could not register for weeks.
"""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest import IngestProcessor
from minimappr.core.node_position_estimator import StationaryKdeState
from minimappr.models import GeoPoint, NodeSpec, NodeType

NODE_ID = "gps-node"
FRAMES_PER_SECOND = 62.5
OLD_POSITION = (0.0, 0.0, 0.0)
FIX_STD_M = 2.0
# The live node's saved count when this was found.
INFLATED_SAMPLE_COUNT = 2_300_000
# What the default cap is chosen for: a node carried to a new spot the same day.
SMALL_MOVE_BUDGET_SECONDS = 3600
# A settled node must also not follow a few minutes of multipath.
SMALL_MOVE_MINIMUM_SECONDS = 600


class _Clock:
    def __init__(self) -> None:
        self.now_s = 1_000.0

    def __call__(self) -> float:
        return self.now_s


def _frame() -> LocalCoordinateFrame:
    return LocalCoordinateFrame(origin=GeoPoint(lat=44.98, lon=-93.26, alt_m=250.0), mode="flat")


def _processor(clock: _Clock, storage=None, **kwargs) -> IngestProcessor:
    settings = Settings()
    return IngestProcessor(
        localization_config=settings.localization_config(),
        fusion_config=settings.fusion_config(),
        registry=SimpleNamespace(),
        buffer=SimpleNamespace(),
        storage=storage or SimpleNamespace(),
        coordinate_frame=_frame(),
        preprocessor_factory=SimpleNamespace(),
        position_fix_monotonic_clock=clock,
        node_position_kde_sample_interval_seconds=settings.node_position_kde_sample_interval_seconds,
        node_position_kde_sample_count_cap=settings.node_position_kde_sample_count_cap,
        **kwargs,
    )


def _settled_state(sample_count: int) -> StationaryKdeState:
    rng = np.random.default_rng(3)
    return StationaryKdeState(
        samples=[(float(x), float(y), 0.0) for x, y in rng.normal(0.0, FIX_STD_M, (2048, 2))],
        seen_count=sample_count,
        estimate=OLD_POSITION,
        horizontal_std_m=FIX_STD_M,
        last_evaluated_seen_count=sample_count,
        last_evaluated_monotonic_s=1_000.0,
    )


def _position_after_frame(processor: IngestProcessor, local_xyz) -> tuple[float, float, float]:
    spec = NodeSpec(
        id=NODE_ID,
        node_type=NodeType.SIRITH_TETRA,
        position_geo=_frame().local_to_geo(local_xyz),
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
        mobility="stationary",
        metadata={"gps": {"signal": "fix_3d", "position_source": "gps_nmea_uart"}},
    )
    normalized, _ = processor._normalize_node_spec(spec)
    return normalized.position_m


def _send_frames(processor: IngestProcessor, clock: _Clock, local_xyz, seconds: float) -> tuple[float, float, float]:
    position = None
    for _ in range(round(seconds * FRAMES_PER_SECOND)):
        position = _position_after_frame(processor, local_xyz)
        clock.now_s += 1.0 / FRAMES_PER_SECOND
    return position


def test_one_second_of_fixes_one_km_away_does_not_move_the_node() -> None:
    clock = _Clock()
    processor = _processor(clock)
    processor._position_kde[NODE_ID] = _settled_state(4000)
    assert _send_frames(processor, clock, (1000.0, 0.0, 0.0), 1.0) == pytest.approx(OLD_POSITION, abs=1e-6)
    # One good fix later nothing of the burst is left.
    clock.now_s += 1.0
    assert _position_after_frame(processor, OLD_POSITION) == pytest.approx(OLD_POSITION, abs=1e-6)
    assert processor._kde_rejection_streak == {}


def test_move_over_100_m_is_accepted_after_60_s_of_consistent_fixes() -> None:
    clock = _Clock()
    processor = _processor(clock)
    processor._position_kde[NODE_ID] = _settled_state(INFLATED_SAMPLE_COUNT)
    moved_to = (150.0, 0.0, 0.0)
    assert _send_frames(processor, clock, moved_to, 55.0) == pytest.approx(OLD_POSITION, abs=1e-6)
    # Frames are 16 ms apart, so 60 one-second samples take 60.4 s.
    assert _send_frames(processor, clock, moved_to, 6.0) == pytest.approx(moved_to, abs=1e-3)


def test_filter_takes_one_sample_per_interval_however_many_frames_arrive() -> None:
    clock = _Clock()
    processor = _processor(clock)
    _send_frames(processor, clock, OLD_POSITION, 10.0)
    assert processor._position_kde[NODE_ID].seen_count == 10


def test_smaller_move_registers_within_the_hour_from_an_inflated_saved_state() -> None:
    clock = _Clock()

    class _SavedState:
        async def list_node_position_estimator_states(self):
            return {NODE_ID: {"state": _settled_state(INFLATED_SAMPLE_COUNT).snapshot(_frame())}}

    # Recomputing every 2 min instead of 30 s only keeps the test short.
    processor = _processor(clock, _SavedState(), node_position_kde_recompute_seconds=120.0)
    asyncio.run(processor.hydrate_position_estimator_states())
    cap = Settings().node_position_kde_sample_count_cap
    assert processor._position_kde[NODE_ID].seen_count == cap

    random.seed(5)
    rng = np.random.default_rng(5)
    moved_to = np.array([30.0, 0.0])
    registered_after_s = None
    for elapsed_s in range(SMALL_MOVE_BUDGET_SECONDS):
        clock.now_s += 1.0
        fix = rng.normal(moved_to, FIX_STD_M)
        position = _position_after_frame(processor, (float(fix[0]), float(fix[1]), 0.0))
        if np.linalg.norm(np.asarray(position[:2]) - moved_to) < FIX_STD_M:
            registered_after_s = elapsed_s
            break
    assert registered_after_s is not None and registered_after_s > SMALL_MOVE_MINIMUM_SECONDS
    assert processor._position_kde[NODE_ID].seen_count == cap


def test_cap_never_drops_below_the_reservoir() -> None:
    """Replacement slots are drawn below the count: a smaller one would freeze part of the reservoir."""
    state = StationaryKdeState(samples=[OLD_POSITION] * 64, seen_count=10_000)
    state.limit_sample_count(8)
    assert state.seen_count == 64
