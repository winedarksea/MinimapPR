"""Which GCC-PHAT band, and which window taper, each microphone pair uses.

Mirrors ``minimappr-core/src/localization_band_policy.rs`` (parity values in
``tests/test_localization_band_policy.py``).

PHAT whitens every bin, so a bin with no coherent signal adds random phase;
the band ceiling is what keeps a compact array's bearing from reversing. That
ceiling is a property of the array's own spacing, so it is derived per array:
c / (2 * d_max) over the array's solving mics (owner decision 2026-11-25).
The SIRITH tetra's widest pair (52.5 mm) gives ~3266 Hz, the planar's 50 mm
diagonal ~3432 Hz. Cross-node pairs have long baselines where c / 2d means
nothing for a broadband TDOA, so they get a wide band plus a Tukey taper that
removes the zero-lag peak a rectangular cut through a loud call leaves on
every channel (E8 bake-off).

Intra-array pairs (2026-12-07): both engines mask them to the c / 2d band
(the Python solvers once correlated every bin, which pulled +100/-120/+147 us
tetra lags to +39/-5/-3 us). An array whose ceiling falls at or below the
band floor (d_max over ~3.4 m: mis-entered offsets) has no valid band, and its
pairs are excluded, never correlated unmasked. They search only the positive
correlation lobe, assuming one array's mics share polarity (a sign-inverted
mic is flagged by ``core/sensor_polarity.py``):
c / 2d keeps the next same-sign peak one period away, but a magnitude search
also takes the negative lobe half a period away, which falls inside
+/- d / c above c / (4 d) (~1.6 kHz on the tetra) and flipped tonal bearings.
A small taper removes the leakage of the rectangular cut, which otherwise
drags strong narrowband lags toward zero (bench sweep windows: 66 deg median
error untapered, 1.7 deg tapered), and PHAT-beta lets a tone's few bins
outweigh the band's noise-only bins once that leakage is gone. The old "taper
worsened tonal bearings" finding was the magnitude-search lobe flip.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

logger = logging.getLogger(__name__)

# Below this widest-pair spacing an array cannot alias: its ceiling is Nyquist.
COINCIDENT_ARRAY_SPACING_M = 1.0e-6
# Whitening exponent of plain PHAT (every bin to unit magnitude).
PLAIN_PHAT_BETA = 1.0
# Shipped intra-array front end (Rust ``INTRA_ARRAY_*_DEFAULT``); evidence in
# the module docstring and TODO "Single-node GCC-PHAT front end".
INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT = 0.05
INTRA_ARRAY_PHAT_BETA_DEFAULT = 0.7
# |tau| (s) up to which GCC-PHAT tries the phase-slope sub-sample refinement
# (Rust ``gcc_phat::DEFAULT_PHASE_SLOPE_MAX_TAU_S``): a 5 cm tetrahedron's
# ~146 us fits; wider baselines (over ~6.9 cm) keep the parabolic peak.
DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS = 200e-6
# Arrays already warned about a ceiling at or below the band floor (once per process).
_WARNED_ARRAYS_WITHOUT_BAND: set[str] = set()


@dataclass(frozen=True, slots=True)
class LocalizationBandPolicy:
    """``0`` ceilings mean: intra-array -> derive from geometry; cross-node -> Nyquist."""

    band_min_hz: float = 50.0
    intra_array_band_max_hz: float = 0.0
    cross_node_band_max_hz: float = 11_000.0
    cross_node_window_taper_fraction: float = 0.2
    # Tukey taper fraction for intra-array pairs; 0 keeps the rectangular cut.
    intra_array_window_taper_fraction: float = INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT
    # Intra-array PHAT-beta: a tone's few bins outweigh the noise-only bins of
    # the band (1 = plain PHAT).
    intra_array_phat_beta: float = INTRA_ARRAY_PHAT_BETA_DEFAULT
    # Cross-node PHAT-beta whitening exponent (1 = plain PHAT): below 1 the
    # empty bins a band-limited source leaves in the wide band count less than
    # its signal bins instead of being raised to equal weight.
    cross_node_phat_beta: float = 0.7
    # Phase-slope refinement |tau| bound for every pair (s).
    phase_slope_max_tau_s: float = DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS


@dataclass(frozen=True, slots=True)
class PairFrontEnd:
    # ``None``: every bin.
    band_hz: tuple[float, float] | None
    taper_fraction: float | None
    phat_beta: float | None = None
    # Search only the positive correlation lobe (intra-array pairs, assuming
    # one array's mics share polarity; ``core/sensor_polarity.py`` checks).
    positive_peak_only: bool = False
    phase_slope_max_tau_s: float = DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS


def array_alias_ceiling_hz(mic_positions_m: Iterable[np.ndarray], sound_speed_mps: float) -> float:
    """c / (2 * widest pair) of one rigid array; 0 (Nyquist) when it cannot alias."""
    positions = [np.asarray(position, dtype=np.float64) for position in mic_positions_m]
    widest_pair_m = 0.0
    for index, first in enumerate(positions):
        for second in positions[index + 1 :]:
            widest_pair_m = max(widest_pair_m, float(np.linalg.norm(first - second)))
    if widest_pair_m < COINCIDENT_ARRAY_SPACING_M:
        return 0.0
    return float(sound_speed_mps) / (2.0 * widest_pair_m)


def normalize_band_hz(band_hz: tuple[float, float] | None, sample_rate_hz: int) -> tuple[float, float] | None:
    """Nyquist-clamped band; a non-positive ceiling means Nyquist. ``None`` = every bin.

    Mirrors the Rust ``gcc_phat::normalize_band_hz``, including its inverted
    band -> no mask behaviour.
    """
    if band_hz is None:
        return None
    low_hz, high_hz = band_hz
    nyquist_hz = 0.5 * float(sample_rate_hz)
    clamped_low_hz = min(max(float(low_hz), 0.0), nyquist_hz)
    clamped_high_hz = nyquist_hz if high_hz <= 0.0 else min(float(high_hz), nyquist_hz)
    if clamped_high_hz <= clamped_low_hz:
        return None
    return clamped_low_hz, clamped_high_hz


class SensorPairFrontEnds:
    """Per-array ceilings of one solve, looked up per sensor pair.

    ``sensor_node_ids`` says which rigid array (node) each sensor is on;
    ``None`` puts every sensor on one array (a single-node solve). Only the
    given (solving) sensors set an array's geometry. Callers skip pairs that
    fail ``pair_has_valid_band`` (Rust ``ChannelPairFrontEnds::pair_has_valid_band``).
    """

    def __init__(
        self,
        policy: LocalizationBandPolicy,
        sensor_positions: Mapping[str, np.ndarray],
        sensor_node_ids: Mapping[str, str] | None,
        sound_speed_mps: float,
    ) -> None:
        self._policy = policy
        self._array_by_sensor = {
            sensor_id: (sensor_node_ids.get(sensor_id, sensor_id) if sensor_node_ids is not None else "")
            for sensor_id in sensor_positions
        }
        self._intra_array_ceiling_hz: dict[str, float] = {}
        for array_id in set(self._array_by_sensor.values()):
            if policy.intra_array_band_max_hz > 0.0:
                self._intra_array_ceiling_hz[array_id] = float(policy.intra_array_band_max_hz)
                continue
            members = [sensor_positions[sensor] for sensor, array in self._array_by_sensor.items() if array == array_id]
            self._intra_array_ceiling_hz[array_id] = array_alias_ceiling_hz(members, sound_speed_mps)
        # 0 is Nyquist (coincident mics); a positive ceiling at or below the
        # floor leaves no band, so those pairs fail closed.
        self._arrays_without_band = {
            array_id
            for array_id, ceiling_hz in self._intra_array_ceiling_hz.items()
            if 0.0 < ceiling_hz <= float(policy.band_min_hz)
        }
        for array_id in self._arrays_without_band - _WARNED_ARRAYS_WITHOUT_BAND:
            _WARNED_ARRAYS_WITHOUT_BAND.add(array_id)
            logger.warning(
                "Array %r: c / (2 d_max) = %.1f Hz is at or below the %.1f Hz band floor (sensor offsets too far "
                "apart?); its intra-array GCC-PHAT pairs are excluded.",
                array_id,
                self._intra_array_ceiling_hz[array_id],
                float(policy.band_min_hz),
            )

    def pair_has_valid_band(self, sensor_a: str, sensor_b: str) -> bool:
        """False for an intra-array pair whose array has no band above the floor."""
        if self.is_cross_node_pair(sensor_a, sensor_b):
            return True
        return self._array_by_sensor.get(sensor_a, sensor_a) not in self._arrays_without_band

    def is_cross_node_pair(self, sensor_a: str, sensor_b: str) -> bool:
        return self._array_by_sensor.get(sensor_a, sensor_a) != self._array_by_sensor.get(sensor_b, sensor_b)

    def pair_front_end(self, sensor_a: str, sensor_b: str) -> PairFrontEnd:
        if self.is_cross_node_pair(sensor_a, sensor_b):
            taper = float(self._policy.cross_node_window_taper_fraction)
            beta = float(self._policy.cross_node_phat_beta)
            return PairFrontEnd(
                band_hz=(float(self._policy.band_min_hz), float(self._policy.cross_node_band_max_hz)),
                taper_fraction=taper if taper > 0.0 else None,
                phat_beta=beta if beta != PLAIN_PHAT_BETA else None,
                phase_slope_max_tau_s=float(self._policy.phase_slope_max_tau_s),
            )
        ceiling_hz = self._intra_array_ceiling_hz.get(self._array_by_sensor.get(sensor_a, sensor_a), 0.0)
        taper = float(self._policy.intra_array_window_taper_fraction)
        beta = float(self._policy.intra_array_phat_beta)
        return PairFrontEnd(
            band_hz=(float(self._policy.band_min_hz), ceiling_hz),
            taper_fraction=taper if taper > 0.0 else None,
            phat_beta=beta if beta != PLAIN_PHAT_BETA else None,
            positive_peak_only=True,
            phase_slope_max_tau_s=float(self._policy.phase_slope_max_tau_s),
        )


def solve_pair_front_ends(
    policy: LocalizationBandPolicy | None,
    sensor_positions: Mapping[str, np.ndarray],
    sensor_ids: Iterable[str],
    sensor_node_ids: Mapping[str, str] | None,
    sound_speed_mps: float,
) -> SensorPairFrontEnds | None:
    """The Python solvers' front ends over ``sensor_ids``; ``None`` without a policy."""
    if policy is None:
        return None
    positions = {sensor_id: sensor_positions[sensor_id] for sensor_id in sensor_ids}
    return SensorPairFrontEnds(policy, positions, sensor_node_ids, sound_speed_mps)


def tukey_taper(window: np.ndarray, taper_fraction: float | None) -> np.ndarray:
    """Copy of ``window`` with a raised-cosine ramp over ``taper_fraction`` of it, half at each end.

    With no taper the window comes back as given (same array and dtype), so an
    untapered pair correlates exactly what it did before the band policy.
    """
    if not taper_fraction or taper_fraction <= 0.0:
        return window
    samples = np.asarray(window, dtype=np.float64)
    length = samples.size
    ramp_samples = min(int(0.5 * min(float(taper_fraction), 1.0) * length), length // 2)
    if ramp_samples == 0:
        return samples
    tapered = samples.copy()
    gains = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_samples) / ramp_samples))
    tapered[:ramp_samples] *= gains
    tapered[length - ramp_samples :] *= gains[::-1]
    return tapered


def band_policy_from_config(config: object) -> LocalizationBandPolicy:
    """The policy a ``LocalizationConfig`` / ``Settings`` carries (shipped defaults for missing keys)."""
    defaults = LocalizationBandPolicy()
    return LocalizationBandPolicy(
        band_min_hz=float(getattr(config, "localization_band_min_hz", defaults.band_min_hz)),
        intra_array_band_max_hz=float(getattr(config, "localization_band_max_hz", defaults.intra_array_band_max_hz)),
        cross_node_band_max_hz=float(
            getattr(config, "localization_cross_node_band_max_hz", defaults.cross_node_band_max_hz)
        ),
        cross_node_window_taper_fraction=float(
            getattr(config, "localization_cross_node_window_taper_fraction", defaults.cross_node_window_taper_fraction)
        ),
        intra_array_window_taper_fraction=float(
            getattr(
                config, "localization_intra_array_window_taper_fraction", defaults.intra_array_window_taper_fraction
            )
        ),
        intra_array_phat_beta=float(
            getattr(config, "localization_intra_array_phat_beta", defaults.intra_array_phat_beta)
        ),
        cross_node_phat_beta=float(getattr(config, "localization_cross_node_phat_beta", defaults.cross_node_phat_beta)),
        phase_slope_max_tau_s=float(
            getattr(config, "localization_phase_slope_max_tau_seconds", defaults.phase_slope_max_tau_s)
        ),
    )
