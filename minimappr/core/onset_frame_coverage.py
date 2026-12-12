"""Lost-packet coverage for onset-cluster SRP, applied per onset frame.

The onset analysis window is zero-filled where packets were lost; GCC-PHAT
cannot tell zero fill from audio. The non-onset solve applies the window's
coverage per pair (``core/localization_pair_coverage.py``); onset clustering
correlates short sub-windows, so the same policy is applied to each frame's own
sub-window instead of the whole window:

* reference sensor: chosen only among the template node's sensors whose
  template span reaches the pair floor (``coverage_admitted_sensor_ids``);
* each pair: the partner's whole search span (the template slides across all
  of it) joined with the reference's template span; below the floor the curve
  is not computed, above it its SRP weight scales by the joint fraction
  (``SensorPairCoverage``);
* noise spectra are estimated from received samples only, since zero-filled
  segments would drag the low-percentile floor to zero and inflate soft SNR.

A window with no gap builds no ``OnsetWindowCoverage``, so a fully covered
input runs the unchanged path byte for byte.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np

from minimappr.core.onset_frame_correlation import PairCorrelationCurve
from minimappr.core.localization_pair_coverage import (
    SensorPairCoverage,
    coverage_admitted_sensor_ids,
    sensor_pair_coverage_for_solve,
)


def received_clip_samples(samples: np.ndarray, coverage: np.ndarray | None) -> np.ndarray:
    """``samples`` where ``coverage`` marks them received. A clip with nothing received
    keeps its (all-zero) samples, so its level reads as zero instead of undefined."""
    if coverage is None or not coverage.any():
        return samples
    return samples[coverage]


@dataclass(slots=True)
class OnsetCoverageCounts:
    """What coverage removed or down-weighted in one analysis window."""

    frames_coverage_excluded: int = 0
    pairs_coverage_excluded: int = 0
    pairs_coverage_downweighted: int = 0
    sensors_coverage_excluded: int = 0


@dataclass(frozen=True, slots=True)
class OnsetWindowCoverage:
    """Coverage masks aligned with the analysis signals, and the pair policy source.

    ``pair_coverage_config`` is whatever ``PairCoveragePolicy.from_config`` reads
    (a ``LocalizationConfig`` / ``Settings``); missing keys use the shipped defaults.
    """

    coverage_masks: Mapping[str, np.ndarray]
    pair_coverage_config: object
    sample_rate_hz: int
    counts: OnsetCoverageCounts = field(default_factory=OnsetCoverageCounts)

    @classmethod
    def for_window(
        cls,
        coverage_masks: Mapping[str, np.ndarray] | None,
        pair_coverage_config: object,
        sample_rate_hz: int,
        sensor_ids: list[str],
    ) -> OnsetWindowCoverage | None:
        """None when no sensor's mask has a gap (the unchanged path)."""
        if not coverage_masks:
            return None
        masks = {
            sensor_id: np.asarray(coverage_masks[sensor_id], dtype=np.bool_)
            for sensor_id in sensor_ids
            if sensor_id in coverage_masks
        }
        if all(mask.all() for mask in masks.values()):
            return None
        return cls(masks, pair_coverage_config, int(sample_rate_hz))

    def received_samples(self, sensor_id: str, signal: np.ndarray) -> np.ndarray:
        mask = self.coverage_masks.get(sensor_id)
        if mask is None or mask.all():
            return signal
        return signal[mask[: signal.size]]

    def sensors_with_a_frame_of_audio(
        self, sensor_signals: Mapping[str, np.ndarray], sensor_ids: list[str], frame_samples: int
    ) -> list[str]:
        """``sensor_ids`` holding at least one frame of received samples (others can join no frame)."""
        kept = [
            sensor_id
            for sensor_id in sensor_ids
            if self.received_samples(sensor_id, np.asarray(sensor_signals[sensor_id])).size >= frame_samples
        ]
        self.counts.sensors_coverage_excluded += len(sensor_ids) - len(kept)
        return kept

    def admitted_reference_sensors(self, node_sensor_ids: list[str], start: int, frame_samples: int) -> list[str]:
        template_masks = {
            sensor_id: self.coverage_masks[sensor_id][start : start + frame_samples]
            for sensor_id in node_sensor_ids
            if sensor_id in self.coverage_masks
        }
        # A node's template sensors pair with other nodes' sensors, so only
        # the own-coverage rule applies here (a point node has one sensor).
        admitted = coverage_admitted_sensor_ids(
            self.pair_coverage_config,
            template_masks,
            node_sensor_ids,
            self.sample_rate_hz,
            require_admitted_pair=False,
        )
        if not admitted:
            self.counts.frames_coverage_excluded += 1
        return admitted

    def admitted_pair(
        self, reference_sensor: str, partner_sensor: str, start: int, frame_samples: int, max_lag_samples: int
    ) -> tuple[bool, SensorPairCoverage | None]:
        """(admitted, coverage to weight its curve by; None = gap-free, weight unchanged)."""
        pair_coverage = self.pair_coverage(reference_sensor, partner_sensor, start, frame_samples, max_lag_samples)
        if pair_coverage is not None and not pair_coverage.admits_pair(reference_sensor, partner_sensor):
            self.counts.pairs_coverage_excluded += 1
            return False, None
        return True, pair_coverage

    def weighted_curve(
        self, curve: PairCorrelationCurve, pair_coverage: SensorPairCoverage | None
    ) -> PairCorrelationCurve:
        if pair_coverage is None:
            return curve
        scaled_weight = pair_coverage.scaled_pair_weight(curve.sensor_a, curve.sensor_b, curve.weight_sum)
        if scaled_weight == curve.weight_sum:
            return curve
        self.counts.pairs_coverage_downweighted += 1
        return replace(curve, weight_sum=scaled_weight)

    def pair_coverage(
        self, reference_sensor: str, partner_sensor: str, start: int, frame_samples: int, max_lag_samples: int
    ) -> SensorPairCoverage | None:
        """Coverage of one template-vs-search pair on the search span; None when both are gap-free there."""
        search_start = start - max_lag_samples
        search_length = frame_samples + 2 * max_lag_samples
        masks: dict[str, np.ndarray] = {}
        partner_mask = self.coverage_masks.get(partner_sensor)
        if partner_mask is not None:
            masks[partner_sensor] = partner_mask[search_start : search_start + search_length]
        reference_mask = self.coverage_masks.get(reference_sensor)
        if reference_mask is not None:
            # The template is only the frame; reference samples outside it never enter the correlation.
            template_on_search_span = np.ones(search_length, dtype=np.bool_)
            template_on_search_span[max_lag_samples : max_lag_samples + frame_samples] = reference_mask[
                start : start + frame_samples
            ]
            masks[reference_sensor] = template_on_search_span
        return sensor_pair_coverage_for_solve(
            self.pair_coverage_config, masks, [reference_sensor, partner_sensor], self.sample_rate_hz
        )


__all__ = ["OnsetCoverageCounts", "OnsetWindowCoverage", "received_clip_samples"]
