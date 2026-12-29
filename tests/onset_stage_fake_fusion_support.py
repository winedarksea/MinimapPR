"""Minimal FusionNode stand-in for driving OnsetSrpLocalizationStage.localize_candidate directly.

Shared by the onset-SRP stage tests; the stage reads only these attributes, so
the stand-in carries exactly those and nothing more.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

from minimappr.config import Settings

DEFAULT_CLASSIFICATION_WINDOW_SECONDS = 30.0


def make_onset_stage_fake_fusion(
    *,
    settings: Settings,
    registry: Any,
    buffer: Any,
    drops: list[str] | None = None,
    classification_window_seconds: float = DEFAULT_CLASSIFICATION_WINDOW_SECONDS,
    **extra_attributes: Callable[..., Any] | Any,
) -> SimpleNamespace:
    """Build the fusion stand-in; `drops` collects silent-drop reasons when given.

    `extra_attributes` lets a caller add stage hooks (e.g. `_build_reference_sensor_candidate`).
    """
    recorded_drops = drops if drops is not None else []
    return SimpleNamespace(
        settings=settings,
        registry=registry,
        buffer=buffer,
        environment_provider=SimpleNamespace(
            get_conditions=lambda _position: SimpleNamespace(
                temperature_c=20.0, humidity_fraction=0.5, pressure_pa=101_325.0,
                wind_speed_mps=0.0, wind_dir_deg=0.0, metadata={},
            )
        ),
        classifier_config=SimpleNamespace(stage_timeout_seconds=30.0),
        localization_config=SimpleNamespace(
            gcc_phat_interp_factor=4,
            localization_far_field_default_range_m=50.0,
            localization_far_field_max_range_m=5_000.0,
            beamformed_classification_min_sensor_count=4,
            classification_window_seconds=classification_window_seconds,
        ),
        _metrics=SimpleNamespace(
            onset_clustering_window_count=0, onset_clustering_accepted_cluster_count=0,
            onset_clustering_tentative_cluster_count=0, onset_clustering_echo_cluster_count=0,
            onset_attribution_promoted_tentative_count=0,
            localization_cross_node_pairs_untrusted_clock_excluded_count=0,
            localization_pairs_coverage_excluded_count=0,
            localization_sensors_coverage_excluded_count=0,
            onset_clustering_frames_coverage_excluded_count=0,
            onset_clustering_pairs_coverage_downweighted_count=0,
        ),
        _record_silent_drop=lambda **kwargs: recorded_drops.append(kwargs["reason"]),
        **extra_attributes,
    )
