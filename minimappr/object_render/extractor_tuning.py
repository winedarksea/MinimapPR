"""Module-local tuning of the LCMV extractor (not operator settings).

The operator-facing knobs (STFT size/hop, loading, null budget, post-filter
floor, fade) live in ``ObjectExtractionConfig`` (Settings contract C1). These
are algorithm constants that only a developer re-tuning against the
separation scoreboard should change.
"""

from __future__ import annotations

from dataclasses import dataclass

from minimappr.core.object_recording_config import (
    DEFAULT_OBJECT_EXTRACTION_ACTIVITY_FADE_MS,
    DEFAULT_OBJECT_EXTRACTION_DIAGONAL_LOADING,
    DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_DIAGONAL_LOADING,
    DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_ENABLED,
    DEFAULT_OBJECT_EXTRACTION_MAX_NULLS,
    DEFAULT_OBJECT_EXTRACTION_POSTFILTER_FLOOR_DB,
    DEFAULT_OBJECT_EXTRACTION_STFT_HOP,
    DEFAULT_OBJECT_EXTRACTION_STFT_SIZE,
    ObjectExtractionConfig,
)
from minimappr.spatial_audio.geometry import SPEED_OF_SOUND_MPS


@dataclass(frozen=True, slots=True)
class LcmvExtractorTuning:
    # STFT frames per processing block; bounds working memory to
    # ~channels * frames_per_block * (stft_size/2+1) complex values per pass.
    frames_per_block: int = 256
    # Fewer target-silent frames than this -> ``spatially_white`` tier
    # (32 frames = 0.17 s at 48 kHz / hop 256: enough for a 4x4 covariance).
    min_target_silent_frames: int = 32
    # Margin around target activity excluded from its noise covariance
    # (probe C: target leakage into R cancels the target).
    target_activity_guard_ms: float = 50.0
    # Interferers closer than this to the target are not nulled (too_close_to_target).
    min_null_angular_separation_deg: float = 5.0
    # A source that must be nulled (a talker the capture policy skipped) needs more: 3 degrees of
    # direction error leaves about -6 dB at 6 degrees from the target, -17 dB at 20 (modelled, not measured).
    min_must_null_angular_separation_deg: float = 20.0
    # Below this the 5 cm tetra cannot separate directions; distortionless constraint only.
    explicit_null_min_frequency_hz: float = 300.0
    # A planned null counts as applied only if the solved weights respond at most this much to its
    # direction (target = 0 dB): far above the rounding error of a sound solve, far below audible.
    applied_null_max_response_db: float = -60.0
    # Recursive smoothing time constant of the post-filter output power.
    postfilter_power_smoothing_ms: float = 15.0
    speed_of_sound_mps: float = SPEED_OF_SOUND_MPS

    def __post_init__(self) -> None:
        if self.frames_per_block <= 0 or self.min_target_silent_frames < 0:
            raise ValueError("frames_per_block must be > 0 and min_target_silent_frames >= 0")
        if self.target_activity_guard_ms < 0.0 or self.min_null_angular_separation_deg < 0.0:
            raise ValueError("guard and separation must be >= 0")
        if self.min_must_null_angular_separation_deg < self.min_null_angular_separation_deg:
            raise ValueError("min_must_null_angular_separation_deg must be >= min_null_angular_separation_deg")
        if self.applied_null_max_response_db >= 0.0:
            raise ValueError("applied_null_max_response_db must be < 0")
        if self.speed_of_sound_mps <= 0.0:
            raise ValueError("speed_of_sound_mps must be > 0")


def default_object_extraction_config() -> ObjectExtractionConfig:
    """``ObjectExtractionConfig`` at the Settings defaults (for offline tools and tests)."""
    return ObjectExtractionConfig(
        stft_size=DEFAULT_OBJECT_EXTRACTION_STFT_SIZE,
        stft_hop=DEFAULT_OBJECT_EXTRACTION_STFT_HOP,
        diagonal_loading_trace_relative=DEFAULT_OBJECT_EXTRACTION_DIAGONAL_LOADING,
        leak_robust_enabled=DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_ENABLED,
        leak_robust_diagonal_loading_trace_relative=DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_DIAGONAL_LOADING,
        max_nulls=DEFAULT_OBJECT_EXTRACTION_MAX_NULLS,
        postfilter_floor_db=DEFAULT_OBJECT_EXTRACTION_POSTFILTER_FLOOR_DB,
        activity_fade_ms=DEFAULT_OBJECT_EXTRACTION_ACTIVITY_FADE_MS,
    )
