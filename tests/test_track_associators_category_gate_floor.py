"""M9: per-category fix-pair gate keeps two birds 4 m apart on two tracks.

Root cause it pins (``core/track_association_gate_floor.py``): the 8 m
always-eligible radius plus a one-fix track's uninformed 4 m^2 filter prior let
the second bird's first fix join the first bird's track.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.track_association_gate_floor import (
    CategoryAssociationGateFloorConfig,
    CategoryFixPairGate,
    fix_pair_gate_rejects,
)
from minimappr.core.track_associators import NearestNeighborAssociator
from minimappr.core.tracking import TrackManager
from minimappr.interfaces import AssociationContext
from minimappr.models import TrackState

SECOND_NS = 1_000_000_000
T0_NS = 1_000 * SECOND_NS
SPECIES = "american robin"
# Two perches 4 m apart horizontally.
PERCH_A_M = (10.0, 20.0, 3.0)
PERCH_B_M = (14.0, 20.0, 3.0)
# Multi-node / tetra fix noise near the array (the wildlife parity scenes use a
# 0.4 m floor + 0.03 m per metre from the layout centre); vertical is 2x worse.
HORIZONTAL_FIX_SIGMA_M = 0.5
FIXES_PER_SESSION = 30
SESSION_SEEDS = range(20)


def _fix_covariance(sigma_m: float) -> list[list[float]]:
    return [[sigma_m**2, 0.0, 0.0], [0.0, sigma_m**2, 0.0], [0.0, 0.0, (2.0 * sigma_m) ** 2]]


async def _alternating_singers_session(
    seed: int,
    *,
    perches: tuple[tuple[float, float, float], ...],
    interval_s: float,
    associator: NearestNeighborAssociator | None = None,
) -> list[list[str]]:
    """Track ids each perch's fixes landed on, the perches singing in turn."""
    rng = np.random.default_rng(seed)
    manager = TrackManager(Settings(), associator=associator)
    sigma = HORIZONTAL_FIX_SIGMA_M
    track_ids_by_perch: list[list[str]] = [[] for _ in perches]
    for index in range(FIXES_PER_SESSION):
        perch_index = index % len(perches)
        noisy = np.asarray(perches[perch_index]) + rng.normal(0.0, [sigma, sigma, 2.0 * sigma])
        state = await manager.update(
            T0_NS + int(index * interval_s * SECOND_NS),
            tuple(float(v) for v in noisy),
            SPECIES,
            0.8,
            label_category="wildlife",
            sensor_count=4,
            measurement_covariance_m2=_fix_covariance(sigma),
            species_evidence={SPECIES: 0.8},
        )
        assert state is not None
        track_ids_by_perch[perch_index].append(state.id)
    return track_ids_by_perch


def _each_perch_owns_exactly_one_track(track_ids_by_perch: list[list[str]]) -> bool:
    owners = [set(ids) for ids in track_ids_by_perch]
    return all(len(ids) == 1 for ids in owners) and len(set.union(*owners)) == len(owners)


@pytest.mark.parametrize("interval_s", [1.0, 1.5])
async def test_two_alternating_birds_four_metres_apart_keep_two_tracks(interval_s: float) -> None:
    for seed in SESSION_SEEDS:
        track_ids_by_perch = await _alternating_singers_session(
            seed, perches=(PERCH_A_M, PERCH_B_M), interval_s=interval_s
        )
        assert _each_perch_owns_exactly_one_track(track_ids_by_perch), (seed, track_ids_by_perch)


async def test_without_the_gate_the_two_birds_merge() -> None:
    """Pins the root cause: the legacy gate merges them into one track."""
    settings = Settings()
    legacy = NearestNeighborAssociator(
        settings.association_distance_m,
        max_gate_m=settings.association_max_gate_m,
        chi2_gate=settings.association_chi2_gate,
        fingerprint_weight=settings.association_fingerprint_weight,
        category_gate_floor=CategoryAssociationGateFloorConfig(enabled=False),
    )
    track_ids_by_perch = await _alternating_singers_session(
        0, perches=(PERCH_A_M, PERCH_B_M), interval_s=1.0, associator=legacy
    )
    assert set(track_ids_by_perch[0]) == set(track_ids_by_perch[1]) == {"trk-00001"}


async def test_a_lone_bird_is_rarely_split() -> None:
    """The extra rejection's price: ~1 % of second fixes (2-DOF chi-squared at 99 %)
    plus >3.5-sigma outliers while the bird is concurrently active. Measured
    3 of 100 thirty-fix sessions split once (the legacy gate: 0 of 100)."""
    fragmented_sessions = 0
    for seed in range(100):
        (track_ids,) = await _alternating_singers_session(seed, perches=(PERCH_A_M,), interval_s=1.0)
        fragmented_sessions += len(set(track_ids)) > 1
    assert fragmented_sessions <= 4


async def test_a_hop_after_silence_keeps_the_track() -> None:
    """Outside the concurrent-activity window the legacy hop-tolerant gate applies
    (mirrors the wildlife parity scene's 5.1 m robin hop after 3.75 s)."""
    manager = TrackManager(Settings())
    covariance = _fix_covariance(0.85)
    first = await manager.update(
        T0_NS, (24.3, -7.0, 1.6), SPECIES, 0.8, label_category="wildlife",
        measurement_covariance_m2=covariance, species_evidence={SPECIES: 0.8},
    )
    second = await manager.update(
        T0_NS + int(3.75 * SECOND_NS), (19.5, -5.5, 1.6), SPECIES, 0.8, label_category="wildlife",
        measurement_covariance_m2=covariance, species_evidence={SPECIES: 0.8},
    )
    assert first is not None and second is not None
    assert second.id == first.id


def _track(track_id: str, position_m, *, last_seen_ns: int, category: str, variance_m2: float = 4.0) -> TrackState:
    return TrackState(
        id=track_id, first_seen_ns=last_seen_ns, last_seen_ns=last_seen_ns, position_m=tuple(position_m),
        position_covariance_m2=np.diag([variance_m2] * 3).tolist(), velocity_mps=(0.0, 0.0, 0.0),
        label="x", label_category=category, iff_category="unknown", confidence=0.5, update_count=1,
        status="tentative", tqi=0.5, capability_tier="full_3d", track_kind="acoustic",
    )


@pytest.mark.parametrize(
    ("detection_category", "expected_match"),
    [("wildlife", None), ("vehicle", "trk-00001"), ("unknown", "trk-00001")],
)
def test_only_listed_categories_are_tightened(detection_category: str, expected_match: str | None) -> None:
    associator = NearestNeighborAssociator(8.0, max_gate_m=32.0, chi2_gate=9.0, fingerprint_weight=0.0)
    track = _track("trk-00001", PERCH_A_M, last_seen_ns=T0_NS, category=detection_category)
    matched = associator.associate(
        T0_NS + SECOND_NS, PERCH_B_M, [track], _fix_covariance(HORIZONTAL_FIX_SIGMA_M),
        AssociationContext(label=SPECIES, label_category=detection_category),
    )
    assert matched == expected_match


def _rejects(residual_m, *, silence_s: float = 1.0, category: str = "wildlife", sigma_m: float | None = 0.5) -> bool:
    covariance = np.asarray(_fix_covariance(sigma_m)) if sigma_m is not None else None
    return fix_pair_gate_rejects(
        CategoryAssociationGateFloorConfig(),
        detection_category=category,
        timestamp_ns=T0_NS + int(silence_s * SECOND_NS),
        track_last_seen_ns=T0_NS,
        residual_m=np.asarray(residual_m, dtype=float),
        measurement_covariance_m2=covariance,
    )


def test_fix_pair_gate_decisions() -> None:
    assert _rejects((4.0, 0.0, 0.0))
    assert not _rejects((1.4, 0.0, 0.0)), "inside the exempt floor"
    assert not _rejects((0.0, 0.0, 4.0)), "vertical-only residual: the test is horizontal"
    assert not _rejects((4.0, 0.0, 0.0), silence_s=2.5), "outside the concurrent-activity window"
    assert not _rejects((4.0, 0.0, 0.0), category="vehicle")
    assert not _rejects((4.0, 0.0, 0.0), category="unknown")
    assert not _rejects((4.0, 0.0, 0.0), sigma_m=None), "no fix covariance, no 2R to test"
    assert not _rejects((4.0, 0.0, 0.0), sigma_m=2.0), "a coarse fix cannot resolve 4 m"
    singular = fix_pair_gate_rejects(
        CategoryAssociationGateFloorConfig(), detection_category="wildlife", timestamp_ns=T0_NS + SECOND_NS,
        track_last_seen_ns=T0_NS, residual_m=np.array([4.0, 0.0, 0.0]), measurement_covariance_m2=np.zeros((3, 3)),
    )
    assert not singular, "a singular fix covariance gives no 2R to test"


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        CategoryAssociationGateFloorConfig(
            gates_by_category={"unknown": CategoryFixPairGate(2.0, 1.5, 9.21)}
        )
    with pytest.raises(ValueError):
        CategoryFixPairGate(concurrent_activity_window_seconds=0.0, consistency_exempt_radius_m=1.5,
                            horizontal_chi2_gate=9.21)
    config = CategoryAssociationGateFloorConfig(gates_by_category={" Wildlife ": CategoryFixPairGate(2.0, 1.5, 9.21)})
    assert set(config.gates_by_category) == {"wildlife"}
