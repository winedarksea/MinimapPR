"""Detects a sign-inverted microphone from intra-array GCC-PHAT pairs.

Intra-array pairs search only the positive correlation lobe
(``core/localization_band_policy.py``). That rests on an *assumption*: every
mic of one array has the same polarity. A mic wired or soldered inverted
breaks it silently: its pairs' true peak is negative, so the positive-only
search returns a sidelobe (a 100 us lag came back as -120 us at quality 0.19).
Falling back to a magnitude search per solve would re-open the negative-lobe
ambiguity the positive search exists to close, so the assumption is checked
instead.

Each positive-only pair also reports |most negative| / most positive
correlation in its lag window. A broadband source gives a decisive ratio: far
above 1 for an inverted pair, far below 1 for a normal one. Tonal sources sit
near 1 and are not counted. A sensor whose decisive pairs are mostly inverted
over enough pairs is flagged: every pair it joins inverts, while each of its
array-mates inverts only in the pairs it shares with it.

A sensor's counts restart when the operator's ``sensor_polarity`` flip of it
changes, so a fixed mic clears on its next solves instead of waiting for the
old inverted pairs to be outvoted. A pair whose lag window is all zero (a
dead or silent channel) has no lobes and counts for nothing. The sidecar
mirror is ``dsp_sensor_polarity_monitor.rs``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GccPhatLobeProbe:
    """Filled in by ``gcc_phat(..., lobe_probe=...)`` on a positive-only search:
    |most negative| / most positive correlation inside the lag window
    (``inf`` when nothing is positive, ``nan`` when not measured or the
    window is all zero)."""

    negative_to_positive_peak_ratio: float = math.nan


@dataclass(frozen=True, slots=True)
class SensorPolarityCheckConfig:
    # A pair counts once |neg|/pos >= this (inverted) or <= its inverse (normal).
    decisive_lobe_ratio: float = 2.0
    # Decisive pairs a sensor needs before it can be flagged.
    min_decisive_pairs: int = 30
    # Share of a sensor's decisive pairs that must be inverted to flag it.
    inverted_fraction: float = 0.8


def polarity_check_config_from_settings(settings: object) -> SensorPolarityCheckConfig:
    defaults = SensorPolarityCheckConfig()
    return SensorPolarityCheckConfig(
        decisive_lobe_ratio=float(
            getattr(settings, "localization_polarity_check_decisive_lobe_ratio", defaults.decisive_lobe_ratio)
        ),
        min_decisive_pairs=int(
            getattr(settings, "localization_polarity_check_min_decisive_pairs", defaults.min_decisive_pairs)
        ),
        inverted_fraction=float(
            getattr(settings, "localization_polarity_check_inverted_fraction", defaults.inverted_fraction)
        ),
    )


@dataclass(slots=True)
class _SensorCounts:
    decisive_pairs: int = 0
    inverted_pairs: int = 0
    # Whether ingest negated the sensor while these pairs were counted.
    operator_flipped: bool = False


@dataclass(slots=True)
class SensorPolarityMonitor:
    """Accumulates pair lobe ratios across solves; flags suspected inverted sensors."""

    config: SensorPolarityCheckConfig = field(default_factory=SensorPolarityCheckConfig)
    _counts: dict[str, _SensorCounts] = field(default_factory=dict)
    _suspected: set[str] = field(default_factory=set)
    decisive_pair_count: int = 0
    inverted_pair_count: int = 0

    def record(
        self,
        checks: Iterable[object] | None,
        operator_flipped: Callable[[str], bool] | None = None,
    ) -> None:
        """``checks``: items with ``sensor_a``, ``sensor_b`` and
        ``negative_to_positive_peak_ratio`` (``models.PairPolarityCheck``).
        ``operator_flipped(sensor_id)``: whether ingest negates the sensor now
        (``NodeRegistry.sensor_flipped_by_operator``); None = never."""
        if not checks:
            return
        checks = list(checks)
        for sensor_id in {sensor for check in checks for sensor in (check.sensor_a, check.sensor_b)}:
            self._follow_operator_flip(sensor_id, bool(operator_flipped(sensor_id)) if operator_flipped else False)
        decisive = self.config.decisive_lobe_ratio
        touched: set[str] = set()
        for check in checks:
            ratio = float(getattr(check, "negative_to_positive_peak_ratio", math.nan))
            if math.isnan(ratio):
                continue
            if ratio >= decisive:
                inverted = True
            elif ratio <= 1.0 / decisive:
                inverted = False
            else:
                continue
            self.decisive_pair_count += 1
            self.inverted_pair_count += int(inverted)
            for sensor_id in (check.sensor_a, check.sensor_b):
                counts = self._counts[sensor_id]
                counts.decisive_pairs += 1
                counts.inverted_pairs += int(inverted)
                touched.add(sensor_id)
        for sensor_id in touched:
            self._update_suspicion(sensor_id)

    def _follow_operator_flip(self, sensor_id: str, flipped: bool) -> None:
        counts = self._counts.get(sensor_id)
        if counts is None:
            self._counts[sensor_id] = _SensorCounts(operator_flipped=flipped)
        elif counts.operator_flipped != flipped:
            # Pairs counted before the flip changed describe other audio.
            self._counts[sensor_id] = _SensorCounts(operator_flipped=flipped)
            self._suspected.discard(sensor_id)

    def _update_suspicion(self, sensor_id: str) -> None:
        counts = self._counts[sensor_id]
        if counts.decisive_pairs < self.config.min_decisive_pairs:
            return
        fraction = counts.inverted_pairs / counts.decisive_pairs
        if fraction >= self.config.inverted_fraction:
            if sensor_id not in self._suspected:
                self._suspected.add(sensor_id)
                logger.warning(
                    "Sensor %s looks polarity-inverted: %d of %d decisive intra-array GCC-PHAT pairs peak "
                    "negative. Positive-lobe TDOAs on its pairs are unreliable; check the mic wiring.",
                    sensor_id,
                    counts.inverted_pairs,
                    counts.decisive_pairs,
                )
        else:
            self._suspected.discard(sensor_id)

    def suspected_inverted_sensors(self) -> list[str]:
        return sorted(self._suspected)
