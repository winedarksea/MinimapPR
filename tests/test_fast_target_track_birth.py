"""Track birth and association for fast targets (use-case plan 3D), end to end.

The E6 fly-by at 25 m/s (``fast_drone_fly_by``) goes through the sidecar
manifest path into a real FusionNode (``tests/continuous_source_tracking_harness.py``).
At the 0.8 s solve cadence the drone moves 20-22.5 m between solves, past the
8 m association distance:

- flags off (today's tracker): every solve births its own track; pinned so a
  default-path change is noticed;
- two-point velocity initialisation + speed-aware gate on: one track for the
  whole fly-by, every solve updating it once, velocity matching truth.

The 8 m/s E6 gate scenes must still pass with the flags on (crossing drones
stay apart, birds next to the drone hold their perches).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.sim.continuous_source_scenes import (
    FAST_DRONE_CRUISE_SPEED_MPS,
    SCENE_BUILDERS,
    SOURCE_KIND_DRONE,
    fast_drone_fly_by,
)
from minimappr.sim.continuous_track_update_metrics import drone_update_gap_gate_failures, score_track_updates
from tests.continuous_source_manifests import SCENE_REPORTER_IDS, SCENE_START_NS
from tests.continuous_source_tracking_harness import default_scene_timing, run_scene

FAST_TARGET_FLAGS_ON = {
    "tracking_two_point_velocity_initialization_enabled": True,
    "tracking_speed_aware_association_gate_enabled": True,
}
DRONE_UPDATE_GAP_BOUND_SECONDS = 1.5 * Settings().trigger_cooldown_seconds
# Same tolerance as the 8 m/s continuous-motion check in test_continuous_source_tracking.py.
SPEED_RATIO_RANGE = (0.65, 1.35)


def _fast_scene():
    return fast_drone_fly_by(default_scene_timing(), reporter_ids=SCENE_REPORTER_IDS)


def test_fast_fly_by_moves_past_the_association_distance_between_solves() -> None:
    scene = _fast_scene()
    positions = np.asarray([solve.true_position_m for solve in scene.solves])
    steps_m = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert float(steps_m.min()) > Settings().association_distance_m * 2
    assert all(solve.true_velocity_mps[0] == FAST_DRONE_CRUISE_SPEED_MPS for solve in scene.solves)


async def test_fast_fly_by_with_default_flags_births_a_track_per_solve(tmp_path: Path) -> None:
    scene = _fast_scene()
    record = await run_scene(tmp_path, scene)
    track_ids = {observation.track_id for observation in record.observations}
    assert len(track_ids) == len(scene.solves)


async def test_fast_fly_by_with_flags_on_keeps_one_track(tmp_path: Path) -> None:
    scene = _fast_scene()
    record = await run_scene(tmp_path, scene, **FAST_TARGET_FLAGS_ON)
    metrics = score_track_updates(scene, record.observations, scene_start_ns=SCENE_START_NS)
    failures = drone_update_gap_gate_failures(scene, metrics, max_update_gap_seconds=DRONE_UPDATE_GAP_BOUND_SECONDS)
    assert failures == [], metrics.summary()
    (source_id,) = scene.source_ids_of_kind(SOURCE_KIND_DRONE)
    assert len(metrics.by_source[source_id].distinct_track_ids) == 1
    track = record.track_for_source(source_id)
    assert track is not None and track.update_count == len(scene.solves)
    speed_ratio = float(np.linalg.norm(track.velocity_mps)) / FAST_DRONE_CRUISE_SPEED_MPS
    assert SPEED_RATIO_RANGE[0] <= speed_ratio <= SPEED_RATIO_RANGE[1], track.velocity_mps


@pytest.mark.parametrize("scene_name", sorted(SCENE_BUILDERS))
async def test_slow_gate_scenes_still_pass_with_flags_on(tmp_path: Path, scene_name: str) -> None:
    scene = SCENE_BUILDERS[scene_name](default_scene_timing(), reporter_ids=SCENE_REPORTER_IDS)
    record = await run_scene(tmp_path, scene, **FAST_TARGET_FLAGS_ON)
    metrics = score_track_updates(scene, record.observations, scene_start_ns=SCENE_START_NS)
    failures = drone_update_gap_gate_failures(scene, metrics, max_update_gap_seconds=DRONE_UPDATE_GAP_BOUND_SECONDS)
    assert failures == [], metrics.summary()
