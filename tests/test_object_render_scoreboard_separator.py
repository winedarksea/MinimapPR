"""R4 LCMV extractor as the scoreboard's ``lcmv_multi_source_extractor`` separator: resolves
through the M5 registry and returns each source aligned to its reference-capsule image."""

from __future__ import annotations

import math

import numpy as np

from minimappr.sim.separation.oracle_reference_separators import SeparationSceneGroundTruth, resolve_separator
from minimappr.sim.separation.stem_bundle import build_synthetic_stem_bundle, stationary_emission

SAMPLE_RATE_HZ = 48_000
SPEED_OF_SOUND_MPS = 343.0
FRAME_COUNT = 48_000
# Regular tetra, 5 cm edge, offset in the site frame like a real node.
NODE_POSITION_M = np.array([2.0, -1.0, 1.5])
TETRA_OFFSETS_M = 0.0177 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
SOURCE_POSITIONS_M = {"bird_a": (12.0, -1.0, 1.5), "bird_b": (2.0, 9.0, 1.5)}
# Partial overlap so each source has target-silent frames for its covariance.
ACTIVE_SECONDS = {"bird_a": (0.0, 0.6), "bird_b": (0.4, 1.0)}


def _delayed(dry: np.ndarray, delay_s: float) -> np.ndarray:
    frequencies = np.fft.rfftfreq(dry.size, 1.0 / SAMPLE_RATE_HZ)
    return np.fft.irfft(np.fft.rfft(dry) * np.exp(-2j * math.pi * frequencies * delay_s), dry.size)


def _scene():
    microphones = NODE_POSITION_M + TETRA_OFFSETS_M
    rng = np.random.default_rng(5)
    stems = {}
    for source_id, position in SOURCE_POSITIONS_M.items():
        start_s, end_s = ACTIVE_SECONDS[source_id]
        dry = np.zeros(FRAME_COUNT)
        start, end = int(start_s * SAMPLE_RATE_HZ), int(end_s * SAMPLE_RATE_HZ)
        dry[start:end] = rng.standard_normal(end - start)
        distances = np.linalg.norm(np.asarray(position) - microphones, axis=1)
        stems[source_id] = np.stack([_delayed(dry, d / SPEED_OF_SOUND_MPS) / d for d in distances])
    emissions = {
        source_id: [stationary_emission(*ACTIVE_SECONDS[source_id], SOURCE_POSITIONS_M[source_id])] for source_id in stems
    }
    bundle = build_synthetic_stem_bundle(SAMPLE_RATE_HZ, {"n": stems}, source_emissions=emissions)
    truth = SeparationSceneGroundTruth(
        bundle, "n", tuple(stems), 0, microphones, SPEED_OF_SOUND_MPS, SAMPLE_RATE_HZ
    )
    return stems, truth


def _projection_snr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    scale = float(np.dot(estimate, reference) / np.dot(reference, reference))
    error = estimate - scale * reference
    return 10.0 * math.log10(np.sum((scale * reference) ** 2) / np.sum(error**2))


def test_lcmv_scoreboard_separator_separates_and_aligns_to_the_reference_capsule():
    stems, truth = _scene()
    mixture = sum(stems.values())
    estimates = resolve_separator("lcmv_multi_source_extractor")(mixture, truth)

    assert set(estimates) == set(stems)
    for source_id, estimate in estimates.items():
        assert estimate.shape == (FRAME_COUNT,)
        start_s, end_s = ACTIVE_SECONDS[source_id]
        # Interior of the activity span (away from the gate fades and STFT edges).
        interior = slice(int(start_s * SAMPLE_RATE_HZ) + 2048, int(end_s * SAMPLE_RATE_HZ) - 2048)
        snr_db = _projection_snr_db(estimate[interior], stems[source_id][0][interior])
        assert snr_db > 20.0, (source_id, snr_db)
