"""Measure the probe-C scene conditions (per-mic SNR, partial overlap) on rendered stems.

Gated scenes must satisfy ``SceneConditionPins``; the measurement is reported for every scene so
a reported-only scene that drifts out of spec is visible too.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from minimappr.sim.separation.separation_gate_config import SceneConditionPins
from minimappr.sim.separation.separation_scene_catalog import SeparationSceneSpec
from minimappr.sim.separation.stem_bundle import StemBundle

DECIBELS_PER_POWER_DECADE = 10.0


@dataclass(frozen=True)
class TargetSceneConditions:
    """Measured conditions for one scored target (seconds and dB)."""

    scene_id: str
    source_id: str
    worst_mic_snr_db: float
    overlap_seconds: float
    interferer_only_seconds: float
    target_solo_seconds: float

    def violations(self, pins: SceneConditionPins) -> list[str]:
        checks = (
            ("worst_mic_snr_db", self.worst_mic_snr_db, pins.minimum_per_mic_snr_db),
            ("overlap_seconds", self.overlap_seconds, pins.minimum_overlap_seconds),
            ("interferer_only_seconds", self.interferer_only_seconds, pins.minimum_interferer_only_seconds),
            ("target_solo_seconds", self.target_solo_seconds, pins.minimum_target_solo_seconds),
        )
        return [
            f"{self.scene_id}/{self.source_id}: {name} {value:.2f} < {minimum:.2f}"
            for name, value, minimum in checks
            if not value >= minimum
        ]

    def to_json_payload(self) -> dict:
        return asdict(self)


def frame_powers(channel_audio: np.ndarray, frame_length: int) -> np.ndarray:
    """Mean-square power of consecutive non-overlapping frames (trailing partial frame dropped)."""
    frame_count = channel_audio.shape[-1] // frame_length
    trimmed = np.asarray(channel_audio[..., : frame_count * frame_length], dtype=np.float64)
    return np.mean(np.square(trimmed.reshape(*trimmed.shape[:-1], frame_count, frame_length)), axis=-1)


def active_frames(channel_audio: np.ndarray, frame_length: int, threshold_below_peak_db: float) -> np.ndarray:
    powers = frame_powers(channel_audio, frame_length)
    peak = float(np.max(powers)) if powers.size else 0.0
    if peak <= 0.0:
        return np.zeros(powers.shape, dtype=bool)
    return powers >= peak * 10.0 ** (-threshold_below_peak_db / DECIBELS_PER_POWER_DECADE)


def _worst_mic_snr_db(target_stem: np.ndarray, noise_stem: np.ndarray | None, active: np.ndarray, frame_length: int) -> float:
    if noise_stem is None:
        return math.inf
    if not np.any(active):
        return -math.inf
    target_power = frame_powers(target_stem, frame_length)[:, active].mean(axis=-1)
    noise_power = frame_powers(noise_stem, frame_length)[:, active].mean(axis=-1)
    with np.errstate(divide="ignore"):
        per_mic_snr_db = DECIBELS_PER_POWER_DECADE * np.log10(target_power / noise_power)
    return float(np.min(per_mic_snr_db))


def measure_scene_conditions(
    scene: SeparationSceneSpec,
    stem_bundle: StemBundle,
    reference_channel: int,
    pins: SceneConditionPins,
) -> list[TargetSceneConditions]:
    """Per scored target: worst-mic SNR and overlap/solo durations on the reference channel."""
    node_id = scene.node_id
    frame_length = max(1, round(pins.activity_frame_seconds * stem_bundle.sample_rate_hz))
    frame_seconds = frame_length / stem_bundle.sample_rate_hz
    activity = {
        source_id: active_frames(
            stem_bundle.source_stem(node_id, source_id)[reference_channel],
            frame_length,
            pins.activity_threshold_below_peak_db,
        )
        for source_id in stem_bundle.node_source_ids(node_id)
    }
    noise_stem = stem_bundle.residual_stem(node_id)
    measurements = []
    for target_id in scene.scored_source_ids:
        target_active = activity[target_id]
        others = [active for source_id, active in activity.items() if source_id != target_id]
        scored_others = [activity[source_id] for source_id in scene.scored_source_ids if source_id != target_id]
        any_interferer = np.any(others, axis=0) if others else np.zeros_like(target_active)
        any_scored_other = np.any(scored_others, axis=0) if scored_others else np.zeros_like(target_active)
        measurements.append(
            TargetSceneConditions(
                scene_id=scene.scene_id,
                source_id=target_id,
                worst_mic_snr_db=_worst_mic_snr_db(
                    stem_bundle.source_stem(node_id, target_id), noise_stem, target_active, frame_length
                ),
                overlap_seconds=float(np.sum(target_active & any_interferer)) * frame_seconds,
                interferer_only_seconds=float(np.sum(~target_active & any_interferer)) * frame_seconds,
                target_solo_seconds=float(np.sum(target_active & ~any_scored_other)) * frame_seconds,
            )
        )
    return measurements
