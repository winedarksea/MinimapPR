"""Grating-lobe frequencies of a compact array (``core.array_spatial_alias``), checked against physics."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from minimappr.core.array_spatial_alias import ArraySpatialAliasModel
from minimappr.object_render.listener_frame_trajectories import cartesian_from_polar
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M

SOUND_SPEED_MPS = 343.0
MAX_FREQUENCY_HZ = 12_000.0
TETRA_M = SIRITH_MIC_POSITIONS_M - SIRITH_MIC_POSITIONS_M.mean(axis=0)
SPHERE_STEP_DEG = 1.0


def _model(positions=TETRA_M) -> ArraySpatialAliasModel:
    return ArraySpatialAliasModel(positions, sound_speed_mps=SOUND_SPEED_MPS, max_frequency_hz=MAX_FREQUENCY_HZ)


def _sphere_directions(step_deg: float) -> np.ndarray:
    azimuths = np.radians(np.arange(-180.0, 180.0, step_deg))
    elevations = np.radians(np.arange(-90.0, 90.0 + step_deg, step_deg))
    az, el = np.meshgrid(azimuths, elevations)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1).reshape(-1, 3)


def _narrowband_response(positions: np.ndarray, true_direction: np.ndarray, candidates: np.ndarray, frequency_hz: float) -> np.ndarray:
    """Normalised pairwise phase-coherence of a plane wave from ``true_direction`` steered to ``candidates``."""
    pairs = list(itertools.combinations(range(len(positions)), 2))
    baselines = np.array([positions[j] - positions[i] for i, j in pairs])
    true_phase = 2 * np.pi * frequency_hz * (baselines @ true_direction) / SOUND_SPEED_MPS
    candidate_phase = 2 * np.pi * frequency_hz * (candidates @ baselines.T) / SOUND_SPEED_MPS
    return np.mean(np.cos(candidate_phase - true_phase[None, :]), axis=1)


def test_tetra_alias_floor_comes_from_its_reciprocal_lattice_not_the_pairwise_rule():
    model = _model()
    pairwise_hz = SOUND_SPEED_MPS / (2 * max(np.linalg.norm(a - b) for a in TETRA_M for b in TETRA_M))
    assert pairwise_hz == pytest.approx(3264, abs=5)
    assert model.minimum_alias_frequency_hz == pytest.approx(4098, abs=5)
    onsets = [model.spatial_alias_onset_frequency_hz(direction) for direction in _sphere_directions(15.0)]
    assert min(onsets) >= model.minimum_alias_frequency_hz - 1e-6
    assert max(onsets) < 5600.0


def test_a_two_microphone_pair_aliases_at_half_a_wavelength_along_its_axis():
    spacing_m = 0.05
    model = _model(np.array([[0.0, 0.0, 0.0], [spacing_m, 0.0, 0.0]]))
    assert model.minimum_alias_frequency_hz == pytest.approx(SOUND_SPEED_MPS / (2 * spacing_m))
    assert model.spatial_alias_onset_frequency_hz(np.array([1.0, 0.0, 0.0])) == pytest.approx(SOUND_SPEED_MPS / (2 * spacing_m))
    # Broadside: path differences are zero, so no twin appears below the cap.
    assert model.spatial_alias_onset_frequency_hz(np.array([0.0, 1.0, 0.0])) == np.inf


@pytest.mark.parametrize("azimuth_deg, elevation_deg", [(130.0, -36.0), (36.9, 5.7), (-119.0, -2.8), (60.0, 0.0)])
def test_a_full_height_twin_appears_exactly_above_the_onset_frequency(azimuth_deg, elevation_deg):
    """Brute-force narrowband SRP over the sphere: at the onset another direction is exactly as coherent as
    the truth (and stays near it just above); at 0.8x the onset every direction away from the truth is
    clearly lower. The twin's lobe grows in over the last ~20% below the onset, which is why the
    localizer only rejects frames whose whole band lies at or above it."""
    model = _model()
    direction = cartesian_from_polar(azimuth_deg, elevation_deg, 1.0)
    onset_hz = model.spatial_alias_onset_frequency_hz(direction)
    candidates = _sphere_directions(SPHERE_STEP_DEG)
    far_from_truth = np.degrees(np.arccos(np.clip(candidates @ direction, -1, 1))) > 30.0
    response = {
        fraction: _narrowband_response(TETRA_M, direction, candidates[far_from_truth], fraction * onset_hz).max()
        for fraction in (0.8, 1.0, 1.02)
    }
    assert response[1.0] >= 0.999
    assert response[1.02] >= 0.98
    assert response[0.8] <= 0.75


def test_the_r13_phantom_is_the_grating_twin_of_the_north_east_bird_at_six_kilohertz():
    """R13's long scene reported ~130 deg az / -36 deg el from 6.0-6.6 kHz frames of the bird at 36.9 deg."""
    model = _model()
    phantom = cartesian_from_polar(130.0, -36.0, 1.0)
    bird = cartesian_from_polar(36.9, 5.7, 1.0)
    difference = bird - phantom
    vectors = model.reciprocal_vectors_per_m
    alignment = vectors @ difference / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(difference))
    best = int(np.argmax(alignment))
    twin_frequency_hz = SOUND_SPEED_MPS * np.linalg.norm(vectors[best]) / np.linalg.norm(difference)
    assert alignment[best] > 0.99
    assert 5988.0 <= twin_frequency_hz <= 6613.0
    assert model.spatial_alias_onset_frequency_hz(phantom) < 5988.0


def test_rejects_degenerate_geometry():
    with pytest.raises(ValueError):
        _model(np.zeros((4, 3)))
    with pytest.raises(ValueError):
        ArraySpatialAliasModel(TETRA_M, sound_speed_mps=0.0, max_frequency_hz=MAX_FREQUENCY_HZ)
