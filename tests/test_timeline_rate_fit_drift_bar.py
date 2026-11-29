"""Plan 4F flip bar, Python direct ingest side (4K): under 20 ppm of crystal
drift on a GPS-stamped node, the fitted-rate buffer timeline must place
samples closer to true time than the nominal-rate timeline as shipped (step
re-anchor + drift slew). The Rust side, scored as cross-node lag error on a
rendered scene, is ``minimappr-sim-gates/tests/timeline_rate_fit_drift.rs``;
with the other node undrifted, that lag error is this placement error.

Packets carry the true time of their first sample plus the same
deterministic +-0.5 ms jitter as the Rust trial.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from minimappr.config import Settings
from minimappr.core.audio_buffer import SensorStreamBuffer
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from minimappr.core.timeline_rate_fit import TimelineRateFitPolicy

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 512
BUFFER_SECONDS = 20.0
START_NS = 1_764_000_000_000_000_000
SCENE_SECONDS = 300
SCORE_AFTER_SECONDS = 60
SCORE_INTERVAL_SECONDS = 5
PACKET_JITTER_NS = 500_000
DRIFT_PPM = 20.0
NANOSECONDS_PER_SECOND = 1_000_000_000
_U64_MASK = (1 << 64) - 1


def _packet_jitter_ns(frame: int) -> int:
    """The Rust trial's per-frame jitter hash (node index 1)."""
    hashed = ((frame ^ (1 << 40)) * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407) & _U64_MASK
    unit = (hashed >> 11) / float(1 << 53)
    return round((unit * 2.0 - 1.0) * PACKET_JITTER_NS)


@dataclass(frozen=True)
class PlacementErrorSummary:
    scored_frames: int
    rms_error_ns: float
    max_abs_error_ns: float
    drift_slews: int


def _placement_errors(*, rate_fit_enabled: bool, drift_ppm: float) -> PlacementErrorSummary:
    policy = replace(
        TimelineDisciplinePolicy.from_settings(Settings()),
        rate_fit=TimelineRateFitPolicy() if rate_fit_enabled else None,
    )
    buffer = SensorStreamBuffer(SAMPLE_RATE_HZ, BUFFER_SECONDS, policy)
    effective_rate_hz = SAMPLE_RATE_HZ * (1.0 + drift_ppm * 1e-6)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    score_every_samples = SCORE_INTERVAL_SECONDS * SAMPLE_RATE_HZ
    errors_ns: list[int] = []
    for frame in range(SCENE_SECONDS * SAMPLE_RATE_HZ // FRAME_SAMPLES):
        sample_index = frame * FRAME_SAMPLES
        true_time_ns = START_NS + round(sample_index / effective_rate_hz * NANOSECONDS_PER_SECOND)
        buffer.append(
            true_time_ns + _packet_jitter_ns(frame),
            silence,
            start_sample_index=sample_index,
            end_sample_index=sample_index + FRAME_SAMPLES,
        )
        if sample_index % score_every_samples < FRAME_SAMPLES and sample_index >= SCORE_AFTER_SECONDS * SAMPLE_RATE_HZ:
            errors_ns.append(buffer.timeline_mapping.time_at_sample_index_ns(sample_index) - true_time_ns)
    errors = np.asarray(errors_ns, dtype=np.float64)
    return PlacementErrorSummary(
        scored_frames=len(errors),
        rms_error_ns=float(np.sqrt(np.mean(errors**2))),
        max_abs_error_ns=float(np.max(np.abs(errors))),
        drift_slews=buffer.timeline_drift_slew_count,
    )


def test_rate_fit_beats_the_nominal_rate_timeline_under_20_ppm_drift() -> None:
    nominal = _placement_errors(rate_fit_enabled=False, drift_ppm=DRIFT_PPM)
    fitted = _placement_errors(rate_fit_enabled=True, drift_ppm=DRIFT_PPM)
    assert nominal.scored_frames > 40 and fitted.scored_frames == nominal.scored_frames
    assert fitted.rms_error_ns < nominal.rms_error_ns, (fitted, nominal)
    assert fitted.max_abs_error_ns < nominal.max_abs_error_ns, (fitted, nominal)
    assert fitted.drift_slews == 0, "with the fit the slew is only a safety net"
    # The fit costs nothing when there is no drift to fit: compared with the
    # nominal-rate timeline on the same undrifted scene (not the drifted one,
    # which any timeline beats).
    undrifted_nominal = _placement_errors(rate_fit_enabled=False, drift_ppm=0.0)
    undrifted_fitted = _placement_errors(rate_fit_enabled=True, drift_ppm=0.0)
    assert undrifted_fitted.rms_error_ns <= undrifted_nominal.rms_error_ns, (undrifted_fitted, undrifted_nominal)
