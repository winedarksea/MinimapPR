"""Per-pair coverage admission and weighting for localization TDOA pairs.

Lost packets are zero-filled in the canonical sensor buffer on purpose
(playback, spectrograms and classifiers need continuous audio; the Rust
``sensor_stream_buffer.rs`` does the same), and each window's coverage mask
says which samples are real. GCC-PHAT cannot tell zero fill from audio, so the
solve uses the mask per pair: a pair's measurement weight is scaled by the
fraction of the window where *both* sensors hold real audio (the joint
fraction), and a pair below ``minimum_pair_covered_fraction`` is not measured.
Tau estimation itself is unchanged.

Linear weight: a pair keeping a fraction f of the window keeps ~f of its
correlated energy, and the TDOA variance bound scales with 1 / energy, so its
inverse-variance weight scales by f.

Defaults, measured 2026-12-07 (synthetic band-limited 500-3000 Hz sources,
16 kHz, 80 ms intra-array and 200 ms cross-node windows, zero-filled gaps of
1-20 ms at five window positions, live 50 Hz high-pass and pair front ends):

- ``minimum_pair_covered_fraction = 0.85``. A gap through a call's energy
  core on one channel of an intra-array pair: joint fraction 0.94 (5 ms) gave
  10 % gross TDOA errors, 0.875 (10 ms) 12-15 %, 0.81 (15 ms) 45 % and
  0.75 (20 ms) 57 %, against 0 % ungapped. The knee lies between 0.875 and
  0.81, and 0.85 is also the sidecar's whole-channel coverage gate.
- ``gap_dilation_seconds = 0``. The high-pass ring does not add measurable
  TDOA damage: the same gaps with and without the 50 Hz high-pass gave median
  / p90 damage 2.00 / 9.0 us vs 1.99 / 8.1 us (continuous source) and
  1.30 / 13.7 us vs 1.24 / 14.2 us (50 % burst). Dilating the mask forward
  by 1-10 ms left the rank correlation between lost fraction and damage
  unchanged (0.444 -> 0.421 continuous); the ring stays above -20 dB of the
  signal for only ~1-2 ms past a gap in that band. A non-zero value dilates
  each gap forward (the high-pass is causal), for low-band sources whose ring
  is longer (~9 ms at -20 dB for 60-400 Hz).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

DEFAULT_MINIMUM_PAIR_COVERED_FRACTION = 0.85
DEFAULT_GAP_DILATION_SECONDS = 0.0
# The Settings keys the Rust sidecar reads (spawn env) for the same rule.
SIDECAR_FORWARDED_PAIR_COVERAGE_SETTING_KEYS: tuple[str, ...] = (
    "localization_pair_min_covered_fraction",
    "localization_pair_coverage_gap_dilation_seconds",
)


@dataclass(frozen=True, slots=True)
class PairCoveragePolicy:
    minimum_pair_covered_fraction: float = DEFAULT_MINIMUM_PAIR_COVERED_FRACTION
    gap_dilation_seconds: float = DEFAULT_GAP_DILATION_SECONDS

    @classmethod
    def from_config(cls, config: object) -> PairCoveragePolicy:
        """The policy a ``LocalizationConfig`` / ``Settings`` carries (shipped defaults for missing keys)."""
        return cls(
            minimum_pair_covered_fraction=float(
                getattr(config, "localization_pair_min_covered_fraction", DEFAULT_MINIMUM_PAIR_COVERED_FRACTION)
            ),
            gap_dilation_seconds=float(
                getattr(config, "localization_pair_coverage_gap_dilation_seconds", DEFAULT_GAP_DILATION_SECONDS)
            ),
        )


def dilate_gaps_forward(coverage_mask: np.ndarray, dilation_samples: int) -> np.ndarray:
    """Coverage with every gap extended ``dilation_samples`` past its end (a causal filter's ring)."""
    covered = np.asarray(coverage_mask, dtype=np.bool_)
    if dilation_samples <= 0 or covered.all():
        return covered
    gap_counts = np.concatenate(([0], np.cumsum(~covered)))
    sample_indices = np.arange(covered.size)
    window_starts = np.maximum(0, sample_indices - dilation_samples)
    return (gap_counts[sample_indices + 1] - gap_counts[window_starts]) == 0


class SensorPairCoverage:
    """Effective (optionally dilated) coverage masks of one solve's sensors.

    A sensor without a mask counts as fully covered, so a solve that passes
    only its gapped sensors' masks weights every other pair exactly as before.
    """

    def __init__(self, policy: PairCoveragePolicy, effective_coverage_masks: Mapping[str, np.ndarray]) -> None:
        self._policy = policy
        self._masks = dict(effective_coverage_masks)

    @classmethod
    def from_coverage_masks(
        cls,
        policy: PairCoveragePolicy,
        coverage_masks: Mapping[str, np.ndarray],
        sample_rate_hz: int,
    ) -> SensorPairCoverage | None:
        """None when no window has a gap: a fully covered solve keeps the unweighted path byte for byte."""
        gapped_masks = {
            sensor_id: np.asarray(mask, dtype=np.bool_)
            for sensor_id, mask in coverage_masks.items()
            if not np.asarray(mask, dtype=np.bool_).all()
        }
        if not gapped_masks:
            return None
        dilation_samples = int(round(max(0.0, policy.gap_dilation_seconds) * sample_rate_hz))
        return cls(
            policy,
            {sensor_id: dilate_gaps_forward(mask, dilation_samples) for sensor_id, mask in gapped_masks.items()},
        )

    def sensor_covered_fraction(self, sensor_id: str) -> float:
        mask = self._masks.get(sensor_id)
        if mask is None or mask.size == 0:
            return 1.0
        return float(np.count_nonzero(mask)) / float(mask.size)

    def pair_covered_fraction(self, sensor_a: str, sensor_b: str) -> float:
        """Fraction of the window where both sensors hold real audio."""
        mask_a = self._masks.get(sensor_a)
        mask_b = self._masks.get(sensor_b)
        if mask_a is None:
            return self.sensor_covered_fraction(sensor_b)
        if mask_b is None:
            return self.sensor_covered_fraction(sensor_a)
        common_length = min(mask_a.size, mask_b.size)
        if common_length == 0:
            return 1.0
        jointly_covered = np.logical_and(mask_a[:common_length], mask_b[:common_length])
        return float(np.count_nonzero(jointly_covered)) / float(common_length)

    def admits_pair(self, sensor_a: str, sensor_b: str) -> bool:
        """A pair sharing no real audio is never admitted, even under a 0.0
        floor (its weight would be 0; the Rust sidecar applies the same rule)."""
        covered_fraction = self.pair_covered_fraction(sensor_a, sensor_b)
        return covered_fraction > 0.0 and covered_fraction >= self._policy.minimum_pair_covered_fraction

    def reference_candidate_pairs(self, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """The admitted ``pairs`` this coverage also admits: a reference is
        chosen from the group they connect, so a mostly zero-filled sensor
        does not anchor every pair of a solve."""
        return [(sensor_a, sensor_b) for sensor_a, sensor_b in pairs if self.admits_pair(sensor_a, sensor_b)]

    def covered_samples(self, sensor_id: str, window: np.ndarray) -> np.ndarray:
        """The really received samples of ``sensor_id``'s window (for level
        estimates: zero fill would bias an RMS low by its fraction)."""
        mask = self._masks.get(sensor_id)
        samples = np.asarray(window)
        if mask is None or mask.size != samples.size:
            return samples
        return samples[mask]

    def jointly_masked_windows(
        self, sensor_windows: Mapping[str, np.ndarray], sensor_ids: list[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        """``sensor_ids``' windows zeroed wherever *any* of them is zero fill,
        and that joint covered fraction.

        Subspace bearing priors (MUSIC / ESPRIT) compare channel phases on one
        common time support; zeroing a gap on every channel keeps the support
        common, where one channel's fill alone would skew its phase. Windows
        without a gap come back unchanged.
        """
        sizes = {np.asarray(sensor_windows[sensor_id]).size for sensor_id in sensor_ids}
        masks = [self._masks[sensor_id] for sensor_id in sensor_ids if sensor_id in self._masks]
        if not masks or len(sizes) != 1 or any(mask.size not in sizes for mask in masks):
            return {sensor_id: sensor_windows[sensor_id] for sensor_id in sensor_ids}, 1.0
        joint_mask = np.logical_and.reduce(masks)
        masked = {
            sensor_id: np.where(joint_mask, np.asarray(sensor_windows[sensor_id]), 0.0).astype(
                np.asarray(sensor_windows[sensor_id]).dtype, copy=False
            )
            for sensor_id in sensor_ids
        }
        return masked, float(np.count_nonzero(joint_mask)) / float(joint_mask.size)

    def scaled_pair_weight(self, sensor_a: str, sensor_b: str, weight: float) -> float:
        """``weight`` scaled by the pair's joint covered fraction (unchanged at full coverage)."""
        covered_fraction = self.pair_covered_fraction(sensor_a, sensor_b)
        if covered_fraction >= 1.0:
            return weight
        return weight * covered_fraction


def coverage_admitted_sensor_ids(
    config: object,
    window_coverage_masks: Mapping[str, np.ndarray],
    sensor_ids: list[str],
    sample_rate_hz: int,
    *,
    require_admitted_pair: bool = True,
) -> list[str]:
    """``sensor_ids`` (order kept) whose own window coverage reaches the pair
    floor and that still share an admitted pair with another kept sensor.

    A pair's joint fraction is at most either sensor's own, so a sensor below
    the floor can join no pair: it leaves the solve and its tier count (a
    tetra with one dead channel solves on the 2D tier rather than as an
    ambiguous coplanar 3D trio), as the sidecar's whole-channel gate drops it.
    A sensor that passes alone but whose every pair fails the joint rule
    (disjoint gaps) leaves too, repeatedly until every kept sensor has a pair
    (the sidecar's `exclude_low_joint_coverage_pairs` does the same).
    ``require_admitted_pair=False`` keeps the own-coverage rule only, for a
    caller whose sensors pair with partners outside ``sensor_ids``.
    """
    pair_coverage = sensor_pair_coverage_for_solve(config, window_coverage_masks, sensor_ids, sample_rate_hz)
    if pair_coverage is None:
        return list(sensor_ids)
    minimum_fraction = PairCoveragePolicy.from_config(config).minimum_pair_covered_fraction
    kept = [
        sensor_id
        for sensor_id in sensor_ids
        if pair_coverage.sensor_covered_fraction(sensor_id) >= minimum_fraction
    ]
    if not require_admitted_pair:
        return kept
    while True:
        paired = [
            sensor_id
            for sensor_id in kept
            if any(pair_coverage.admits_pair(sensor_id, partner) for partner in kept if partner != sensor_id)
        ]
        if len(paired) == len(kept):
            return kept
        kept = paired


def sensor_pair_coverage_for_solve(
    config: object,
    window_coverage_masks: Mapping[str, np.ndarray],
    solve_sensor_ids: list[str],
    sample_rate_hz: int,
) -> SensorPairCoverage | None:
    """The solving sensors' pair coverage under ``config``'s policy; None when none of their windows has a gap."""
    return SensorPairCoverage.from_coverage_masks(
        PairCoveragePolicy.from_config(config),
        {sensor_id: window_coverage_masks[sensor_id] for sensor_id in solve_sensor_ids if sensor_id in window_coverage_masks},
        sample_rate_hz,
    )


def coverage_removed_every_pair(pair_stats: object, measurements: list) -> bool:
    """True when window coverage dropped pairs and none was measured: amplitude
    ratios (or priors) must not carry a solve whose timing evidence was zero fill."""
    return int(getattr(pair_stats, "pairs_coverage_excluded", 0)) > 0 and not measurements


def pair_coverage_result_update(pair_coverage: SensorPairCoverage | None, pair_stats: object) -> dict[str, int]:
    """``LocalizationResult`` fields reporting a solve's coverage-dropped and
    down-weighted pairs; empty (fields stay None) when no window had a gap."""
    if pair_coverage is None:
        return {}
    return {
        "pairs_coverage_excluded": int(getattr(pair_stats, "pairs_coverage_excluded", 0)),
        "pairs_coverage_downweighted": int(getattr(pair_stats, "pairs_coverage_downweighted", 0)),
    }
