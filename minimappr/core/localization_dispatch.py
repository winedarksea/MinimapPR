"""Runtime localization algorithm dispatch for Phase 2."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field

import numpy as np

from minimappr.config import LocalizationConfig, Settings
from minimappr.core.advanced_localization import EspritLocalizer, MusicLocalizer, SRPPhatLocalizer
from minimappr.core.ambi_atob import alias_cutoff_from_positions
from minimappr.core.localization import (
    LocalizationEngine,
    LocalizationError,
    dominant_frequency_hz,
)
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.far_field_model_selection import CompactArrayGuardSettings
from minimappr.core.localization_band_policy import band_policy_from_config
from minimappr.core.localization_pair_coverage import SensorPairCoverage
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.core.localization_uncertainty import (
    apply_frequency_covariance_scaling,
    covariance_to_nested_list,
)
from minimappr.interfaces import Localizer
from minimappr.models import LocalizationResult


logger = logging.getLogger(__name__)

# Aperture threshold (metres) that separates tight co-located arrays (e.g. 5 cm
# tetrahedral) from distributed multi-node arrays. Used only for algorithm
# selection; radial refinement is always attempted regardless of aperture.
_TIGHT_ARRAY_APERTURE_M: float = 0.35


def _array_aperture_m(sensor_positions: dict[str, np.ndarray]) -> float:
    sensor_ids = sorted(sensor_positions.keys())
    if len(sensor_ids) < 2:
        return 0.0
    positions = [sensor_positions[sensor_id] for sensor_id in sensor_ids]
    return float(
        max(
            np.linalg.norm(positions[i] - positions[j])
            for i in range(len(positions))
            for j in range(i + 1, len(positions))
        )
    )


@dataclass(frozen=True, slots=True)
class _WavelengthObservability:
    alias_cutoff_hz: float
    dominant_frequency_hz: float
    wavelength_factor: float


@dataclass(slots=True)
class LocalizationDispatcher:
    strategy: str = "fixed"
    default_algorithm: str = "gcc_phat"
    # Settings.localization_refine_confidence_threshold (see its rationale).
    refine_confidence_threshold: float = 0.62
    wavelength_gating_enabled: bool = True
    wavelength_penalty_floor: float = 0.25
    algorithms: dict[str, Localizer] = field(default_factory=dict)
    _fallback: Localizer = field(init=False, repr=False)
    _last_algorithm: str = field(init=False, default="gcc_phat", repr=False)
    _last_attempted: str = field(init=False, default="gcc_phat", repr=False)
    _fallback_count: int = field(init=False, default=0, repr=False)
    _config_bypassed_count: int = field(init=False, default=0, repr=False)
    _config_bypass_warned: bool = field(init=False, default=False, repr=False)
    _supports_cache: dict[tuple[int, str, str], tuple[object, bool]] = field(
        init=False, repr=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        if "gcc_phat" not in self.algorithms:
            self.algorithms["gcc_phat"] = LocalizationEngine()
        if self.wavelength_penalty_floor < 0.0 or self.wavelength_penalty_floor > 1.0:
            raise ValueError("wavelength_penalty_floor must be in [0,1]")
        self._fallback = self.algorithms["gcc_phat"]
        if self.default_algorithm not in self.algorithms:
            self.default_algorithm = "gcc_phat"
        self._last_algorithm = "gcc_phat"
        self._last_attempted = "gcc_phat"
        self._fallback_count = 0
        self._config_bypassed_count = 0
        self._config_bypass_warned = False
        self._supports_cache = {}

    def last_algorithm_name(self) -> str:
        return self._last_algorithm

    def last_attempted_algorithm_name(self) -> str:
        return self._last_attempted

    def fallback_count(self) -> int:
        return self._fallback_count

    def config_bypassed_count(self) -> int:
        return self._config_bypassed_count

    def _normalized_strategy(self) -> str:
        return self.strategy.strip().lower()

    def select_algorithm_name(self, sensor_positions: dict[str, np.ndarray]) -> str:
        strategy = self._normalized_strategy()
        if strategy == "fixed":
            return self.default_algorithm
        if strategy == "geometry_aware":
            return self._geometry_aware_choice(sensor_positions)
        if strategy == "cascade":
            return self.default_algorithm
        return self.default_algorithm

    def localize(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        half_space: str | None = None,
        node_position_std_m: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        result = self._localize_for_strategy(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            half_space=half_space,
            node_position_std_m=node_position_std_m,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            sensor_pair_coverage=sensor_pair_coverage,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        )
        return self._apply_wavelength_penalty(
            result=result,
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
        )

    def localize_2d(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        fixed_z_m: float | None = None,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        node_position_std_m: dict[str, float] | None = None,
    ) -> LocalizationResult:
        fallback = self._fallback
        if not hasattr(fallback, "localize_2d"):
            return self.localize(
                sensor_positions=sensor_positions,
                sensor_windows=sensor_windows,
                sample_rate_hz=sample_rate_hz,
                temperature_c=temperature_c,
                humidity_fraction=humidity_fraction,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
                sensor_node_ids=sensor_node_ids,
                cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
                sensor_pair_coverage=sensor_pair_coverage,
                node_position_std_m=node_position_std_m,
            )
        self._last_attempted = "gcc_phat"
        if self.default_algorithm != "gcc_phat":
            self._config_bypassed_count += 1
            if not self._config_bypass_warned:
                self._config_bypass_warned = True
                logging.getLogger(__name__).warning(
                    "localize_2d: configured algorithm %r is bypassed — 2D path always uses gcc_phat. "
                    "Fix the position/geometry before treating this as the correct algorithm.",
                    self.default_algorithm,
                )
        optional_kwargs: dict[str, object] = {}
        if sensor_timing_uncertainty_seconds is not None and self._localizer_supports_sensor_timing_uncertainty_seconds(
            fallback,
            method_name="localize_2d",
        ):
            optional_kwargs["sensor_timing_uncertainty_seconds"] = sensor_timing_uncertainty_seconds
        # Phase 5: node identity lets the engine's 2D path lift the cross-node
        # tau ceiling and weight cross-node pairs by clock uncertainty.
        # Signature-probed so lightweight test/downstream localizer stubs stay usable.
        if sensor_node_ids is not None and self._localizer_supports_parameter(
            fallback,
            parameter_name="sensor_node_ids",
            method_name="localize_2d",
        ):
            optional_kwargs["sensor_node_ids"] = sensor_node_ids
        if cross_node_untrusted_sensor_ids:
            if not self._localizer_supports_parameter(
                fallback, parameter_name="cross_node_untrusted_sensor_ids", method_name="localize_2d"
            ):
                raise LocalizationError("2D localizer does not support cross_node_untrusted_sensor_ids")
            optional_kwargs["cross_node_untrusted_sensor_ids"] = cross_node_untrusted_sensor_ids
        # A localizer that cannot weight pairs by coverage still solves, as before.
        if sensor_pair_coverage is not None and self._localizer_supports_parameter(
            fallback, parameter_name="sensor_pair_coverage", method_name="localize_2d"
        ):
            optional_kwargs["sensor_pair_coverage"] = sensor_pair_coverage
        # Stated node position accuracy widens the 2D covariance, as on the 3D path.
        if node_position_std_m and self._localizer_supports_parameter(
            fallback, parameter_name="node_position_std_m", method_name="localize_2d"
        ):
            optional_kwargs["node_position_std_m"] = node_position_std_m
        result = fallback.localize_2d(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            fixed_z_m=fixed_z_m,
            **optional_kwargs,
        )
        self._record_algorithm_provenance(
            result,
            attempted_algorithm="gcc_phat",
            resolved_algorithm="gcc_phat",
        )
        return self._apply_wavelength_penalty(
            result=result,
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
        )

    def _localize_for_strategy(
        self,
        *,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        half_space: str | None = None,
        node_position_std_m: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        if self._normalized_strategy() == "cascade":
            return self._localize_with_cascade(
                sensor_positions=sensor_positions,
                sensor_windows=sensor_windows,
                sample_rate_hz=sample_rate_hz,
                temperature_c=temperature_c,
                humidity_fraction=humidity_fraction,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
                sensor_node_ids=sensor_node_ids,
                sensor_gain_offsets_db=sensor_gain_offsets_db,
                half_space=half_space,
                node_position_std_m=node_position_std_m,
                cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
                sensor_pair_coverage=sensor_pair_coverage,
                sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
            )
        return self._localize_selected_algorithm(
            name=self.select_algorithm_name(sensor_positions),
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            half_space=half_space,
            node_position_std_m=node_position_std_m,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            sensor_pair_coverage=sensor_pair_coverage,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        )

    def _localize_selected_algorithm(
        self,
        *,
        name: str,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        half_space: str | None = None,
        node_position_std_m: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        return self._run_algorithm(
            name=name,
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            half_space=half_space,
            node_position_std_m=node_position_std_m,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            sensor_pair_coverage=sensor_pair_coverage,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        )

    def _geometry_aware_choice(self, sensor_positions: dict[str, np.ndarray]) -> str:
        sensor_count = len(sensor_positions)
        aperture = _array_aperture_m(sensor_positions)

        if sensor_count >= 4 and aperture <= _TIGHT_ARRAY_APERTURE_M and "esprit" in self.algorithms:
            return "esprit"
        if sensor_count >= 4 and aperture <= (_TIGHT_ARRAY_APERTURE_M * 5.0) and "music" in self.algorithms:
            return "music"
        if sensor_count >= 4 and "srp_phat" in self.algorithms:
            return "srp_phat"
        return "gcc_phat"

    def _localize_with_cascade(
        self,
        *,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        half_space: str | None = None,
        node_position_std_m: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        result = self._localize_selected_algorithm(
            name=self.default_algorithm,
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            half_space=half_space,
            node_position_std_m=node_position_std_m,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            sensor_pair_coverage=sensor_pair_coverage,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        )
        if not self._should_refine_cascade_result(result):
            return result

        best = result
        best_name = self.default_algorithm
        for name in self._cascade_refinement_names():
            if name == self.default_algorithm or name not in self.algorithms:
                continue
            try:
                candidate = self._localize_selected_algorithm(
                    name=name,
                    sensor_positions=sensor_positions,
                    sensor_windows=sensor_windows,
                    sample_rate_hz=sample_rate_hz,
                    temperature_c=temperature_c,
                    humidity_fraction=humidity_fraction,
                    sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
                    sensor_node_ids=sensor_node_ids,
                    sensor_gain_offsets_db=sensor_gain_offsets_db,
                    half_space=half_space,
                    node_position_std_m=node_position_std_m,
                    cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
                    sensor_pair_coverage=sensor_pair_coverage,
                    sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
                )
                if candidate.confidence > best.confidence:
                    best = candidate
                    best_name = name
            except LocalizationError:
                continue
        self._record_algorithm_provenance(
            best,
            attempted_algorithm=self.default_algorithm,
            resolved_algorithm=best_name,
        )
        if best_name != self.default_algorithm:
            self._fallback_count += 1
        return best

    def _should_refine_cascade_result(self, result: LocalizationResult) -> bool:
        return result.confidence < self.refine_confidence_threshold

    @staticmethod
    def _cascade_refinement_names() -> tuple[str, ...]:
        return ("music", "esprit", "srp_phat")

    def _run_algorithm(
        self,
        *,
        name: str,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        half_space: str | None = None,
        node_position_std_m: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        localizer = self.algorithms.get(name, self._fallback)
        attempted = name if name in self.algorithms else "gcc_phat"
        self._last_attempted = attempted
        try:
            result = self._call_localizer(
                localizer=localizer,
                localizer_name=attempted,
                sensor_positions=sensor_positions,
                sensor_windows=sensor_windows,
                sample_rate_hz=sample_rate_hz,
                temperature_c=temperature_c,
                humidity_fraction=humidity_fraction,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
                sensor_node_ids=sensor_node_ids,
                sensor_gain_offsets_db=sensor_gain_offsets_db,
                half_space=half_space,
                node_position_std_m=node_position_std_m,
                cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
                sensor_pair_coverage=sensor_pair_coverage,
                sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
            )
            self._record_algorithm_provenance(
                result,
                attempted_algorithm=attempted,
                resolved_algorithm=attempted,
            )
            return result
        except LocalizationError:
            if name == "gcc_phat":
                raise
            result = self._call_localizer(
                localizer=self._fallback,
                localizer_name="gcc_phat",
                sensor_positions=sensor_positions,
                sensor_windows=sensor_windows,
                sample_rate_hz=sample_rate_hz,
                temperature_c=temperature_c,
                humidity_fraction=humidity_fraction,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
                sensor_node_ids=sensor_node_ids,
                sensor_gain_offsets_db=sensor_gain_offsets_db,
                half_space=half_space,
                node_position_std_m=node_position_std_m,
                cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
                sensor_pair_coverage=sensor_pair_coverage,
                sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
            )
            self._fallback_count += 1
            self._record_algorithm_provenance(
                result,
                attempted_algorithm=attempted,
                resolved_algorithm="gcc_phat",
            )
            return result

    def _record_algorithm_provenance(
        self,
        result: LocalizationResult,
        *,
        attempted_algorithm: str,
        resolved_algorithm: str,
    ) -> None:
        self._last_attempted = attempted_algorithm
        self._last_algorithm = resolved_algorithm
        result.attempted_algorithm = attempted_algorithm
        result.resolved_algorithm = resolved_algorithm

    def _apply_wavelength_penalty(
        self,
        *,
        result: LocalizationResult,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
    ) -> LocalizationResult:
        if not self.wavelength_gating_enabled:
            return result

        observability = self._compute_wavelength_observability(
            reference_sensor=result.reference_sensor,
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
        )
        if observability is None:
            return result

        result.alias_cutoff_hz = observability.alias_cutoff_hz
        result.dominant_frequency_hz = observability.dominant_frequency_hz
        result.wavelength_factor = observability.wavelength_factor
        result.confidence = float(
            np.clip(result.confidence * observability.wavelength_factor, 0.0, 1.0)
        )
        # Item B: inflate lateral covariance when signal frequency is well below
        # alias cutoff — angular resolution degrades for low-frequency signals.
        if result.position_covariance_m2 is not None:
            centroid_m = np.mean(
                np.vstack([
                    np.asarray(sensor_positions[sid], dtype=np.float64)
                    for sid in sorted(sensor_positions)
                ]),
                axis=0,
            )
            source_m = np.asarray(result.position_m, dtype=np.float64)
            bearing_vec = source_m - centroid_m
            scaled_cov = apply_frequency_covariance_scaling(
                covariance_m2=np.asarray(result.position_covariance_m2, dtype=np.float64),
                bearing_unit_vec=bearing_vec,
                dominant_frequency_hz=observability.dominant_frequency_hz,
                alias_cutoff_hz=observability.alias_cutoff_hz,
            )
            result.position_covariance_m2 = covariance_to_nested_list(scaled_cov)
        return result

    def _compute_wavelength_observability(
        self,
        *,
        reference_sensor: str,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
    ) -> _WavelengthObservability | None:
        reference_window = self._reference_window_for_observability(
            reference_sensor=reference_sensor,
            sensor_windows=sensor_windows,
        )
        if reference_window is None or len(sensor_positions) < 2:
            return None

        sensor_ids = sorted(sensor_positions.keys())
        positions = np.vstack([np.asarray(sensor_positions[sensor_id], dtype=np.float64) for sensor_id in sensor_ids])
        alias_cutoff_hz = alias_cutoff_from_positions(
            positions,
            c_sound=speed_of_sound_mps(temperature_c, humidity_fraction),
        )
        dominant_hz = dominant_frequency_hz(reference_window, sample_rate_hz)
        return _WavelengthObservability(
            alias_cutoff_hz=float(max(alias_cutoff_hz, 0.0)),
            dominant_frequency_hz=float(max(dominant_hz, 0.0)),
            wavelength_factor=self._wavelength_factor(alias_cutoff_hz, dominant_hz),
        )

    @staticmethod
    def _reference_window_for_observability(
        *,
        reference_sensor: str,
        sensor_windows: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        reference_window = sensor_windows.get(reference_sensor)
        if reference_window is None and sensor_windows:
            return next(iter(sensor_windows.values()))
        return reference_window

    def _wavelength_factor(self, alias_cutoff_hz: float, dominant_hz: float) -> float:
        if alias_cutoff_hz <= 0.0 or dominant_hz <= 0.0:
            return 1.0
        return float(
            np.clip(
                alias_cutoff_hz / max(dominant_hz, alias_cutoff_hz),
                self.wavelength_penalty_floor,
                1.0,
            )
        )

    def _localizer_supports_sensor_timing_uncertainty_seconds(self, localizer, *, method_name: str = "localize") -> bool:
        return self._localizer_supports_parameter(
            localizer,
            parameter_name="sensor_timing_uncertainty_seconds",
            method_name=method_name,
        )

    def _localizer_supports_parameter(
        self,
        localizer,
        *,
        parameter_name: str,
        method_name: str = "localize",
    ) -> bool:
        # Memoized per (localizer, method, parameter): inspect.signature() is
        # expensive on the localize hot path and the algorithms dict is fixed at
        # construction. The cached localizer reference keeps the object alive so
        # its id cannot be recycled.
        key = (id(localizer), method_name, parameter_name)
        cached = self._supports_cache.get(key)
        if cached is not None and cached[0] is localizer:
            return cached[1]
        supported = self._probe_localizer_parameter(
            localizer,
            parameter_name=parameter_name,
            method_name=method_name,
        )
        self._supports_cache[key] = (localizer, supported)
        return supported

    @staticmethod
    def _probe_localizer_parameter(
        localizer,
        *,
        parameter_name: str,
        method_name: str,
    ) -> bool:
        method = getattr(localizer, method_name, None)
        if method is None:
            return False
        try:
            return parameter_name in inspect.signature(method).parameters
        except (TypeError, ValueError):
            return isinstance(localizer, LocalizationEngine) and parameter_name in {
                "sensor_timing_uncertainty_seconds",
                "sensor_node_ids",
            }

    def _call_localizer(
        self,
        *,
        localizer,
        localizer_name: str,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        half_space: str | None = None,
        node_position_std_m: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        """Call a localizer while preserving compatibility with plugin implementations."""
        localization_kwargs: dict[str, object] = {}
        if sensor_timing_uncertainty_seconds is not None:
            if self._localizer_supports_sensor_timing_uncertainty_seconds(localizer):
                localization_kwargs["sensor_timing_uncertainty_seconds"] = sensor_timing_uncertainty_seconds
            else:
                logger.warning(
                    "Localization algorithm %s does not support sensor_timing_uncertainty_seconds; falling back to gcc_phat",
                    localizer_name,
                )
                raise LocalizationError(
                    f"Localization algorithm '{localizer_name}' does not support sensor_timing_uncertainty_seconds"
                )
        if (
            sensor_node_ids is not None
            and self._localizer_supports_parameter(
                localizer,
                parameter_name="sensor_node_ids",
            )
        ):
            localization_kwargs["sensor_node_ids"] = sensor_node_ids
        if (
            sensor_gain_offsets_db is not None
            and self._localizer_supports_parameter(
                localizer,
                parameter_name="sensor_gain_offsets_db",
            )
        ):
            localization_kwargs["sensor_gain_offsets_db"] = sensor_gain_offsets_db
        if (
            half_space is not None
            and self._localizer_supports_parameter(
                localizer,
                parameter_name="half_space",
            )
        ):
            localization_kwargs["half_space"] = half_space
        if (
            node_position_std_m is not None
            and self._localizer_supports_parameter(
                localizer,
                parameter_name="node_position_std_m",
            )
        ):
            localization_kwargs["node_position_std_m"] = node_position_std_m
        if cross_node_untrusted_sensor_ids:
            # Like timing uncertainty: a localizer that cannot refuse the
            # untrusted cross-node pairs would silently solve with them.
            if not self._localizer_supports_parameter(localizer, parameter_name="cross_node_untrusted_sensor_ids"):
                raise LocalizationError(
                    f"Localization algorithm '{localizer_name}' does not support cross_node_untrusted_sensor_ids"
                )
            localization_kwargs["cross_node_untrusted_sensor_ids"] = cross_node_untrusted_sensor_ids
        if sensor_pair_coverage is not None and self._localizer_supports_parameter(
            localizer, parameter_name="sensor_pair_coverage"
        ):
            localization_kwargs["sensor_pair_coverage"] = sensor_pair_coverage
        if sound_speed_uncertainty_fraction is not None and self._localizer_supports_parameter(
            localizer, parameter_name="sound_speed_uncertainty_fraction"
        ):
            localization_kwargs["sound_speed_uncertainty_fraction"] = sound_speed_uncertainty_fraction
        return localizer.localize(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            **localization_kwargs,
        )


def build_localizer_from_settings(settings: Settings | LocalizationConfig) -> Localizer:
    cfg = settings.localization_config() if isinstance(settings, Settings) else settings
    # A LocalizationConfig has no separate toggle: its default behavior is the
    # same automatic policy as Settings.  With only one node represented in the
    # window, no cross-node pair is formed, so this is intrinsically a no-op.
    cross_node_enabled = bool(getattr(settings, "localization_cross_node_tdoa_enabled", True))
    band_policy = band_policy_from_config(cfg)
    compact_array_guard = CompactArrayGuardSettings.from_config(cfg)
    bearing_observed_obs_floor = float(cfg.localization_obs_factor_bearing_floor)
    # One cross-node lag policy for every algorithm (core/pair_search_window.py).
    cross_node_search_kwargs = {
        "cross_node_tdoa_enabled": cross_node_enabled,
        "cross_node_clock_search_margin": CrossNodeClockSearchMargin.from_settings(cfg),
    }
    gcc = LocalizationEngine(
        max_tau_s=cfg.localization_max_tau_seconds,
        interp_factor=cfg.gcc_phat_interp_factor,
        node_bearing_strength=cfg.localization_node_bearing_strength,
        amplitude_ratio_strength=cfg.localization_amplitude_ratio_strength,
        far_field_default_range_m=cfg.localization_far_field_default_range_m,
        far_field_max_range_m=cfg.localization_far_field_max_range_m,
        **cross_node_search_kwargs,
        bearing_observed_obs_floor=bearing_observed_obs_floor,
        band_policy=band_policy,
        curvature_evidence_timing_floor_seconds=cfg.localization_curvature_evidence_timing_floor_seconds,
        compact_array_minimum_near_field_range_apertures=(
            cfg.localization_compact_array_minimum_near_field_range_apertures
        ),
        cone_radial_std_floor_m=cfg.localization_cone_radial_std_floor_m,
        tdoa_outlier_scale_seconds=cfg.localization_tdoa_outlier_scale_seconds,
        sound_speed_uncertainty_fraction=cfg.localization_sound_speed_uncertainty_fraction,
        network_curvature_guard_enabled=cfg.localization_network_curvature_guard_enabled,
    )
    algorithms: dict[str, Localizer] = {
        "gcc_phat": gcc,
        "srp_phat": SRPPhatLocalizer(
            max_tau_s=cfg.localization_max_tau_seconds,
            grid_resolution_m=cfg.localization_srp_grid_resolution_m,
            search_padding_m=cfg.localization_search_padding_m,
            interp=cfg.gcc_phat_interp_factor,
            far_field_default_range_m=cfg.localization_far_field_default_range_m,
            far_field_max_range_m=cfg.localization_far_field_max_range_m,
            far_field_azimuth_step_deg=cfg.localization_music_azimuth_step_deg,
            far_field_elevation_step_deg=cfg.localization_music_elevation_step_deg,
            node_bearing_strength=cfg.localization_node_bearing_strength,
            amplitude_ratio_strength=cfg.localization_amplitude_ratio_strength,
            band_policy=band_policy,
            compact_array_guard=compact_array_guard,
            bearing_observed_obs_floor=bearing_observed_obs_floor,
            cone_radial_std_floor_m=cfg.localization_cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=cfg.localization_tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=cfg.localization_sound_speed_uncertainty_fraction,
            **cross_node_search_kwargs,
        ),
        "music": MusicLocalizer(
            max_tau_s=cfg.localization_max_tau_seconds,
            azimuth_step_deg=cfg.localization_music_azimuth_step_deg,
            elevation_step_deg=cfg.localization_music_elevation_step_deg,
            freq_min_hz=cfg.localization_subspace_freq_min_hz,
            freq_max_hz=cfg.localization_subspace_freq_max_hz,
            interp=cfg.gcc_phat_interp_factor,
            far_field_default_range_m=cfg.localization_far_field_default_range_m,
            far_field_max_range_m=cfg.localization_far_field_max_range_m,
            node_bearing_strength=cfg.localization_node_bearing_strength,
            amplitude_ratio_strength=cfg.localization_amplitude_ratio_strength,
            band_policy=band_policy,
            compact_array_guard=compact_array_guard,
            bearing_observed_obs_floor=bearing_observed_obs_floor,
            cone_radial_std_floor_m=cfg.localization_cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=cfg.localization_tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=cfg.localization_sound_speed_uncertainty_fraction,
            **cross_node_search_kwargs,
        ),
        "esprit": EspritLocalizer(
            max_tau_s=cfg.localization_max_tau_seconds,
            freq_min_hz=cfg.localization_subspace_freq_min_hz,
            freq_max_hz=cfg.localization_subspace_freq_max_hz,
            interp=cfg.gcc_phat_interp_factor,
            far_field_default_range_m=cfg.localization_far_field_default_range_m,
            far_field_max_range_m=cfg.localization_far_field_max_range_m,
            node_bearing_strength=cfg.localization_node_bearing_strength,
            amplitude_ratio_strength=cfg.localization_amplitude_ratio_strength,
            band_policy=band_policy,
            compact_array_guard=compact_array_guard,
            bearing_observed_obs_floor=bearing_observed_obs_floor,
            cone_radial_std_floor_m=cfg.localization_cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=cfg.localization_tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=cfg.localization_sound_speed_uncertainty_fraction,
            **cross_node_search_kwargs,
        ),
    }
    return LocalizationDispatcher(
        strategy=cfg.localization_strategy,
        default_algorithm=cfg.localization_algorithm,
        refine_confidence_threshold=cfg.localization_refine_confidence_threshold,
        wavelength_gating_enabled=cfg.wavelength_gating_enabled,
        wavelength_penalty_floor=cfg.wavelength_penalty_floor,
        algorithms=algorithms,
    )
