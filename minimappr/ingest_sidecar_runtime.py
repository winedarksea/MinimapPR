"""Managed ingest sidecar runtime helpers.

This module isolates process supervision, readiness probing, and launch
environment assembly so the FastAPI entrypoint does not need to own the full
sidecar runtime lifecycle inline.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import json
import logging
import os
import platform
import signal
import urllib.error
import urllib.request
from pathlib import Path
from typing import Awaitable, Callable

from minimappr.config import (
    DEFAULT_INGEST_SIDECAR_BINARY_PATH,
    IngestSidecarProcessConfig,
    IngestSidecarStartupConfig,
    Settings,
)
from minimappr.core.continuous_classifier_clip_settings import sidecar_continuous_classifier_clip_environment
from minimappr.core.detector_family_settings import sidecar_detector_family_environment
from minimappr.core.faint_continuous_detection_settings import sidecar_faint_continuous_detection_environment
from minimappr.core.front_end_fidelity_settings import sidecar_front_end_fidelity_environment
from minimappr.core.height_constrained_localization_settings import sidecar_height_constrained_environment
from minimappr.core.localization_band_policy import (
    INTRA_ARRAY_PHAT_BETA_DEFAULT,
    INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT,
)
from minimappr.core.onset_clustering_sidecar_forwarding import onset_clustering_sidecar_environment
from minimappr.core.planar_half_space import DEFAULT_PLANAR_HALF_SPACE
from minimappr.core.localization_pair_coverage import PairCoveragePolicy
from minimappr.utils.platform_compatibility import FORCE_KILL_SIGNAL
from minimappr.core.localization_overhaul_config import (
    DEFAULT_MIN_LOCALIZATION_CONFIDENCE,
    RUST_FORWARDED_LOCALIZATION_SETTING_KEYS,
    sidecar_environment_value,
    sidecar_environment_variable_name,
)


_runtime_logger = logging.getLogger(__name__)


class IngestSidecarRuntimeState:
    """Mutable runtime health for the supervised ingest sidecar process."""

    __slots__ = ("status", "pid", "restart_count", "last_exit_code", "_current_process")

    def __init__(self) -> None:
        self.status: str = "disabled"
        self.pid: int | None = None
        self.restart_count: int = 0
        self.last_exit_code: int | None = None
        self._current_process: "asyncio.subprocess.Process | None" = None


def ingest_sidecar_is_running(state) -> bool:
    sidecar_state: IngestSidecarRuntimeState | None = getattr(state, "sidecar_state", None)
    return bool(
        state.settings.ingest_sidecar_enabled
        and sidecar_state is not None
        and sidecar_state.status == "running"
    )


def should_autostart_ingest_sidecar(settings) -> bool:
    """Return True when the managed sidecar process should be started."""
    return (
        getattr(settings, "process_role", "combined") != "ingest"
        and getattr(settings, "ingest_backend", "rust") == "rust"
        and settings.ingest_sidecar_enabled
        and not settings.direct_ingest_enabled
    )


def _sidecar_healthcheck_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/healthz"


def ingest_sidecar_startup_config(settings) -> IngestSidecarStartupConfig:
    startup_config_factory = getattr(settings, "ingest_sidecar_startup_config", None)
    if callable(startup_config_factory):
        return startup_config_factory()
    return IngestSidecarStartupConfig(
        ready_timeout_seconds=float(getattr(settings, "ingest_sidecar_ready_timeout_seconds", 5.0)),
        ready_poll_interval_seconds=float(getattr(settings, "ingest_sidecar_ready_poll_interval_seconds", 0.1)),
        healthcheck_timeout_seconds=float(getattr(settings, "ingest_sidecar_healthcheck_timeout_seconds", 0.5)),
    )


def ingest_sidecar_process_config(settings) -> IngestSidecarProcessConfig:
    process_config_factory = getattr(settings, "ingest_sidecar_process_config", None)
    if callable(process_config_factory):
        return process_config_factory()
    sidecar_port = int(getattr(settings, "ingest_sidecar_port", getattr(settings, "ingest_port", 8081)))
    return IngestSidecarProcessConfig(
        binary_path=Path(getattr(settings, "ingest_sidecar_binary_path", DEFAULT_INGEST_SIDECAR_BINARY_PATH)),
        spool_dir=Path(getattr(settings, "ingest_spool_dir")),
        consumer_name=str(getattr(settings, "ingest_consumer_name", "python-ingest")),
        ingest_port=int(getattr(settings, "ingest_port", sidecar_port)),
        sidecar_port=sidecar_port,
        storage_mode=str(getattr(settings, "ingest_storage_mode", "spool")),
        total_journal_budget_bytes=int(getattr(settings, "ingest_sidecar_total_journal_budget_bytes", 268_435_456)),
        admission_reserve_bytes=int(getattr(settings, "ingest_sidecar_admission_reserve_bytes", 16_777_216)),
        allow_non_tmpfs_journal=bool(getattr(settings, "ingest_sidecar_allow_non_tmpfs_journal", False)),
        memory_only_live_path=bool(getattr(settings, "ingest_sidecar_memory_only_live_path", True)),
    )


def _sidecar_hybrid_render_enabled(settings) -> bool:
    """Whether the sidecar should run the BirdNET hybrid band-split render.

    Replaces the old ``runtime_profile == "birdnet_hybrid_production"`` gate:
    hybrid render is enabled when the resolved classifier backend is BirdNET
    and the classification audio source is beamformed.
    """
    # Resolve from configuration, not imports in the API process. The sidecar
    # classifier environment may intentionally contain different model extras.
    birdnet_active = bool(getattr(settings, "birdnet_enabled", True))
    audio_source = getattr(settings, "classification_audio_source", "beamformed")
    return birdnet_active and str(audio_source).strip().lower() == "beamformed"


def sidecar_classification_window_seconds(settings) -> float:
    classification_window_seconds = float(getattr(settings, "classification_window_seconds", 0.0))
    if classification_window_seconds > 0.0:
        return classification_window_seconds
    return float(getattr(settings, "localization_window_seconds", 0.08))


def sidecar_classifier_render_min_interval_seconds(
    settings,
    *,
    classification_window_seconds: float,
) -> float:
    classifier_render_min_interval_seconds = float(
        getattr(settings, "classifier_render_min_interval_seconds", 0.0)
    )
    if classifier_render_min_interval_seconds > 0.0:
        return classifier_render_min_interval_seconds

    overlap_seconds = float(getattr(settings, "birdnet_chunk_overlap_seconds", 0.0))
    if classification_window_seconds > 0.0 and overlap_seconds >= 0.0:
        return max(0.0, classification_window_seconds - overlap_seconds)
    return 0.0


def sidecar_coverage_wait_environment(settings) -> dict[str, str]:
    """Env handoff for the sidecar's cross-node coverage wait (Rust
    `localization_coverage_wait.rs`). Fallbacks track the Settings defaults."""
    return {
        "MINIMAPPR_LOCALIZATION_COVERAGE_WAIT_ALL_STREAMING_NODES_ENABLED": str(
            bool(getattr(settings, "localization_coverage_wait_all_streaming_nodes_enabled", True))
        ).lower(),
        "MINIMAPPR_LOCALIZATION_COVERAGE_STALL_BUDGET_SECONDS": str(
            float(getattr(settings, "localization_coverage_stall_budget_seconds", 0.5))
        ),
        "MINIMAPPR_LOCALIZATION_COVERAGE_TOTAL_CAP_SECONDS": str(
            float(getattr(settings, "localization_coverage_total_cap_seconds", 0.0))
        ),
    }


def sidecar_pair_coverage_environment(settings) -> dict[str, str]:
    """Env handoff for the sidecar's joint-coverage pair rule and coverage
    pair weights (Rust `dsp_solve_pair_coverage.rs`), the same policy as
    ``core/localization_pair_coverage.py``. Kept apart from the sidecar's
    whole-channel ``min_coverage_ratio``."""
    policy = PairCoveragePolicy.from_config(settings)
    return {
        "MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION": str(float(policy.minimum_pair_covered_fraction)),
        "MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS": str(float(policy.gap_dilation_seconds)),
    }


def _settings_dataclass_default(setting_key: str) -> object:
    settings_field = Settings.__dataclass_fields__[setting_key]
    if settings_field.default_factory is not dataclasses.MISSING:
        return settings_field.default_factory()
    return settings_field.default


def sidecar_localization_solve_environment(settings) -> dict[str, str]:
    """Env handoff for the sidecar's solve geometry, clock and trigger knobs.

    Partial settings objects (test doubles) fall back to the Settings dataclass
    defaults so the sidecar never sees a value Python would not have used.
    """
    environment: dict[str, str] = {}
    for setting_key in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS:
        value = getattr(settings, setting_key, None)
        if value is None:
            value = _settings_dataclass_default(setting_key)
        environment[sidecar_environment_variable_name(setting_key)] = sidecar_environment_value(value)
    return environment


def _sidecar_classifier_command_json(
    settings,
    *,
    default_classifier_command_json_builder: Callable[[object], str | None],
) -> str | None:
    classifier_command_json = os.environ.get("MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON")
    if classifier_command_json is not None:
        return classifier_command_json
    return default_classifier_command_json_builder(settings)


SITE_GEOMETRY_LAUNCH_ENVIRONMENT_VARIABLE = "MINIMAPPR_SITE_GEOMETRY_JSON"


def build_ingest_sidecar_environment(
    settings,
    *,
    default_classifier_command_json_builder: Callable[[object], str | None],
    site_geometry_json: str | None = None,
) -> dict[str, str]:
    process_config = ingest_sidecar_process_config(settings)
    classification_window_seconds = sidecar_classification_window_seconds(settings)
    classifier_render_min_interval_seconds = sidecar_classifier_render_min_interval_seconds(
        settings,
        classification_window_seconds=classification_window_seconds,
    )
    env = {
        **os.environ,
        # Keep spool dir in sync with the Python consumer regardless of what
        # env vars the operator may have set for the Rust binary directly.
        "MINIMAPPR_INGEST_SPOOL_DIR": str(process_config.spool_dir),
        "MINIMAPPR_INGEST_CONSUMER_NAME": process_config.consumer_name,
        "MINIMAPPR_INGEST_PORT": str(process_config.ingest_port),
        "MINIMAPPR_SIDECAR_PORT": str(process_config.sidecar_port),
        "MINIMAPPR_SIDECAR_STORAGE_MODE": process_config.storage_mode,
        "MINIMAPPR_SIDECAR_TOTAL_JOURNAL_BUDGET_BYTES": str(
            process_config.total_journal_budget_bytes
        ),
        "MINIMAPPR_SIDECAR_ADMISSION_RESERVE_BYTES": str(
            process_config.admission_reserve_bytes
        ),
        "MINIMAPPR_SIDECAR_ALLOW_NON_TMPFS_JOURNAL": str(
            process_config.allow_non_tmpfs_journal
        ).lower(),
        "MINIMAPPR_SIDECAR_MEMORY_ONLY_LIVE_PATH": str(
            process_config.memory_only_live_path
        ).lower(),
        "MINIMAPPR_INGEST_PREPROCESS_STAGES_JSON": json.dumps(
            _resolved_default_ingest_stages(settings), separators=(",", ":")
        ),
        "MINIMAPPR_NODE_AUDIO_OVERRIDES_JSON": json.dumps(
            _canonical_node_audio_overrides(settings), separators=(",", ":")
        ),
        "MINIMAPPR_SIDECAR_HYBRID_RENDER_ENABLED": str(
            _sidecar_hybrid_render_enabled(settings)
        ).lower(),
        "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE": str(
            getattr(settings, "classification_audio_source", "beamformed")
        ),
        "MINIMAPPR_MIN_LOCALIZATION_CONFIDENCE": str(
            getattr(settings, "min_localization_confidence", DEFAULT_MIN_LOCALIZATION_CONFIDENCE)
        ),
        "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS": str(
            getattr(settings, "localization_window_seconds", 0.08)
        ),
        "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": str(classification_window_seconds),
        "MINIMAPPR_CLASSIFIER_RENDER_MIN_INTERVAL_SECONDS": str(classifier_render_min_interval_seconds),
        "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS": str(
            getattr(settings, "max_sensor_buffer_seconds", 32.0)
        ),
        "MINIMAPPR_DSP_LOCALIZATION_RMS_GATE": str(
            getattr(settings, "trigger_rms", 0.001)
        ),
        "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": str(
            getattr(settings, "trigger_cooldown_seconds", 0.8)
        ),
        # Coverage race fix: the sidecar holds a cluster localization until
        # every streaming member node covers the window, with the same
        # stall-budget / total-cap meaning as sensor_span_coverage_wait.py.
        **sidecar_coverage_wait_environment(settings),
        **sidecar_localization_solve_environment(settings),
        # Three point nodes (height_constrained_solve_config.rs); off by default.
        **sidecar_height_constrained_environment(settings),
        **sidecar_pair_coverage_environment(settings),
        # Use-case plan 0A: detector-family policies / enables, event clips,
        # score pooling, and the onset_* Settings as one JSON variable.
        **sidecar_detector_family_environment(settings),
        # Plan 3E: rate-limited continuous-source clips on cadence solves.
        **sidecar_continuous_classifier_clip_environment(settings),
        # Wave 2: the stale-stream purge window, shared with Python ingest's trigger-state reset.
        **sidecar_faint_continuous_detection_environment(settings),
        **onset_clustering_sidecar_environment(settings),
        # Use-case Wave 4: f32le render / pcm24le raw frames, shared sound speed,
        # reported position fix (localization_timeline_rate_fit_enabled rides
        # with the localization solve env above).
        **sidecar_front_end_fidelity_environment(settings),
        # Attribution binds labels by classifier segment-row times, so the
        # sidecar asks its helper for rows on every render (plan 1F).
        "MINIMAPPR_ONSET_ATTRIBUTION_ENABLED": str(bool(getattr(settings, "onset_attribution_enabled", False))).lower(),
        "MINIMAPPR_CLASSIFIER_RENDER_HIGH_BAND_REFERENCE_MIC_ENABLED": str(
            bool(getattr(settings, "classifier_render_high_band_reference_mic_enabled", False))
        ).lower(),
        # Fallbacks track the Settings defaults (core/localization_band_policy.py):
        # a 50 Hz floor, each array's own c / 2d ceiling (max 0), and a wide,
        # tapered band for cross-node pairs.
        "MINIMAPPR_LOCALIZATION_BAND_MIN_HZ": str(
            getattr(settings, "localization_band_min_hz", 50.0)
        ),
        "MINIMAPPR_LOCALIZATION_BAND_MAX_HZ": str(
            getattr(settings, "localization_band_max_hz", 0.0)
        ),
        "MINIMAPPR_LOCALIZATION_CROSS_NODE_BAND_MAX_HZ": str(
            getattr(settings, "localization_cross_node_band_max_hz", 11_000.0)
        ),
        "MINIMAPPR_LOCALIZATION_CROSS_NODE_WINDOW_TAPER_FRACTION": str(
            getattr(settings, "localization_cross_node_window_taper_fraction", 0.2)
        ),
        "MINIMAPPR_LOCALIZATION_INTRA_ARRAY_WINDOW_TAPER_FRACTION": str(
            getattr(
                settings,
                "localization_intra_array_window_taper_fraction",
                INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT,
            )
        ),
        "MINIMAPPR_LOCALIZATION_INTRA_ARRAY_PHAT_BETA": str(
            getattr(settings, "localization_intra_array_phat_beta", INTRA_ARRAY_PHAT_BETA_DEFAULT)
        ),
        "MINIMAPPR_LOCALIZATION_CROSS_NODE_PHAT_BETA": str(
            getattr(settings, "localization_cross_node_phat_beta", 0.7)
        ),
        # Undeclared planar nodes' half-space (core/planar_half_space.py rule).
        "MINIMAPPR_LOCALIZATION_PLANAR_HALF_SPACE": str(
            getattr(settings, "localization_planar_half_space", DEFAULT_PLANAR_HALF_SPACE)
        ),
        # Phase 2: propagate the localization range envelope so the sidecar's
        # far-field search matches the Python solver (default 1 km).
        "MINIMAPPR_LOCALIZATION_FAR_FIELD_DEFAULT_RANGE_M": str(
            getattr(settings, "localization_far_field_default_range_m", 50.0)
        ),
        "MINIMAPPR_LOCALIZATION_FAR_FIELD_MAX_RANGE_M": str(
            getattr(settings, "localization_far_field_max_range_m", _settings_dataclass_default("localization_far_field_max_range_m"))
        ),
        # Compact-array collapse guard for the sidecar's single-array onset refinement.
        "MINIMAPPR_LOCALIZATION_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS": str(
            getattr(
                settings,
                "localization_curvature_evidence_timing_floor_seconds",
                _settings_dataclass_default("localization_curvature_evidence_timing_floor_seconds"),
            )
        ),
        "MINIMAPPR_LOCALIZATION_COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_APERTURES": str(
            getattr(
                settings,
                "localization_compact_array_minimum_near_field_range_apertures",
                _settings_dataclass_default("localization_compact_array_minimum_near_field_range_apertures"),
            )
        ),
        # Inverted-mic check thresholds (core/sensor_polarity.py; sidecar
        # dsp_sensor_polarity_monitor.rs), so both paths flag the same mic.
        **{
            f"MINIMAPPR_{key.upper()}": str(getattr(settings, key, _settings_dataclass_default(key)))
            for key in (
                "localization_polarity_check_decisive_lobe_ratio",
                "localization_polarity_check_min_decisive_pairs",
                "localization_polarity_check_inverted_fraction",
            )
        },
        "MINIMAPPR_DEFAULT_TEMPERATURE_C": str(getattr(settings, "default_temperature_c", 20.0)),
        "MINIMAPPR_DEFAULT_HUMIDITY": str(getattr(settings, "default_humidity", 0.5)),
        "MINIMAPPR_SITE_ORIGIN_LAT": str(getattr(settings, "site_origin_lat", 0.0)),
        "MINIMAPPR_SITE_ORIGIN_LON": str(getattr(settings, "site_origin_lon", 0.0)),
        "MINIMAPPR_SITE_ORIGIN_ALT_M": str(getattr(settings, "site_origin_alt_m", 0.0)),
        "MINIMAPPR_BIRDNET_TRIGGER_MIN_CONFIDENCE": str(
            getattr(settings, "birdnet_trigger_min_confidence", 0.4)
        ),
        "MINIMAPPR_BIRDNET_GEO_MIN_CONFIDENCE": str(
            getattr(settings, "birdnet_geo_min_confidence", 0.03)
        ),
    }
    classifier_command_json = _sidecar_classifier_command_json(
        settings,
        default_classifier_command_json_builder=default_classifier_command_json_builder,
    )
    if classifier_command_json is not None:
        env["MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON"] = classifier_command_json
    if site_geometry_json is not None:
        # Same body as POST /api/v1/dsp/geometry, so the first solve already
        # runs in Python's site frame instead of the sidecar's automatic one.
        env[SITE_GEOMETRY_LAUNCH_ENVIRONMENT_VARIABLE] = site_geometry_json
    return env


def _resolved_default_ingest_stages(settings) -> list[dict[str, object]]:
    """Resolve the same fixed/causal default chain used by Python ingest."""
    if not bool(getattr(settings, "preprocess_enabled", True)):
        return []
    stages: list[dict[str, object]] = []
    gain = float(getattr(settings, "ingest_gain_multiplier", 1.0))
    if gain != 1.0:
        import math

        stages.append({"type": "gain", "db": 20.0 * math.log10(gain)})
    highpass_hz = float(getattr(settings, "audio_highpass_hz", 0.0))
    lowpass_hz = float(getattr(settings, "audio_lowpass_hz", 0.0))
    if highpass_hz > 0.0:
        stages.append({"type": "highpass", "cutoff_hz": highpass_hz, "order": 4})
    if lowpass_hz > 0.0:
        stages.append({"type": "lowpass", "cutoff_hz": lowpass_hz, "order": 4})
    return stages


def _canonical_node_audio_overrides(settings) -> dict[str, dict[str, object]]:
    resolved: dict[str, dict[str, object]] = {}
    for node_id, raw in dict(getattr(settings, "node_audio_overrides", {}) or {}).items():
        override = dict(raw)
        if isinstance(override.get("stages"), list):
            resolved[str(node_id)] = {"stages": override["stages"]}
            continue
        stages: list[dict[str, object]] = []
        gains = override.get("channel_gains_db", override.get("mic_gains_db"))
        if isinstance(gains, list) and gains:
            stages.append({"type": "channel_gain", "db_by_channel": gains})
        elif float(override.get("gain_db", 0.0)) != 0.0:
            stages.append({"type": "gain", "db": float(override["gain_db"])})
        if float(override.get("hp_hz", 0.0) or 0.0) > 0.0:
            stages.append({"type": "highpass", "cutoff_hz": float(override["hp_hz"]), "order": 4})
        if float(override.get("lp_hz", 0.0) or 0.0) > 0.0:
            stages.append({"type": "lowpass", "cutoff_hz": float(override["lp_hz"]), "order": 4})
        resolved[str(node_id)] = {"stages": stages}
    return resolved


def ingest_stream_consumer_runtime(
    state,
    *,
    ingest_runtime_base_url_builder: Callable[[object], str],
    stream_consumer_config_class,
):
    settings = getattr(state, "settings", None)
    sidecar_state = getattr(state, "sidecar_state", None)
    ingest_transport = getattr(state, "ingest_transport", None)
    if settings is None or ingest_transport is None:
        return None
    if getattr(settings, "ingest_backend", "python") != "rust":
        return None
    if sidecar_state is None or sidecar_state.status != "running":
        return None
    return {
        "config": stream_consumer_config_class(
            sidecar_base_url=ingest_runtime_base_url_builder(settings),
        ),
        "ingest_transport": ingest_transport,
        "audio_buffer": getattr(state, "audio_buffer", None),
        "coordinate_frame": getattr(state, "coordinate_frame", None),
    }


def build_ingest_stream_consumer(
    state,
    *,
    ingest_stream_consumer_class,
    ingest_runtime_base_url_builder: Callable[[object], str],
    stream_consumer_config_class,
):
    runtime = ingest_stream_consumer_runtime(
        state,
        ingest_runtime_base_url_builder=ingest_runtime_base_url_builder,
        stream_consumer_config_class=stream_consumer_config_class,
    )
    if runtime is None:
        return None
    return ingest_stream_consumer_class(
        config=runtime["config"],
        ingest_transport=runtime["ingest_transport"],
        audio_buffer=runtime["audio_buffer"],
        coordinate_frame=runtime["coordinate_frame"],
    )


async def _stop_ingest_stream_consumer(
    state,
    consumer,
    *,
    clear_state_attrs: Callable[..., None],
    logger,
    reason: str,
) -> bool:
    try:
        await consumer.stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to stop ingest stream consumer while %s: %s", reason, exc)
        return False
    if getattr(state, "ingest_stream_consumer", None) is consumer:
        clear_state_attrs(state, "ingest_stream_consumer")
    return True


async def ensure_ingest_stream_consumer_running(
    state,
    *,
    clear_state_attrs: Callable[..., None],
    ingest_stream_consumer_class,
    ingest_runtime_base_url_builder: Callable[[object], str],
    logger,
    stream_consumer_config_class,
) -> bool:
    runtime = ingest_stream_consumer_runtime(
        state,
        ingest_runtime_base_url_builder=ingest_runtime_base_url_builder,
        stream_consumer_config_class=stream_consumer_config_class,
    )
    consumer = getattr(state, "ingest_stream_consumer", None)
    if runtime is None:
        if consumer is not None:
            await _stop_ingest_stream_consumer(
                state,
                consumer,
                clear_state_attrs=clear_state_attrs,
                logger=logger,
                reason="disabling sidecar SSE consumption",
            )
        return False

    desired_config = runtime["config"]
    desired_transport = runtime["ingest_transport"]
    desired_audio_buffer = runtime["audio_buffer"]
    desired_coordinate_frame = runtime["coordinate_frame"]
    consumer_already_present = consumer is not None
    if consumer is not None:
        consumer_config = getattr(consumer, "_config", None)
        consumer_transport = getattr(consumer, "_ingest_transport", None)
        consumer_audio_buffer = getattr(consumer, "_audio_buffer", None)
        consumer_coordinate_frame = getattr(consumer, "_coordinate_frame", None)
        if (
            getattr(consumer_config, "sidecar_base_url", None) != desired_config.sidecar_base_url
            or consumer_transport is not desired_transport
            or consumer_audio_buffer is not desired_audio_buffer
            or consumer_coordinate_frame is not desired_coordinate_frame
        ):
            if not await _stop_ingest_stream_consumer(
                state,
                consumer,
                clear_state_attrs=clear_state_attrs,
                logger=logger,
                reason="replacing sidecar SSE configuration",
            ):
                return consumer.is_running
            consumer = None
            consumer_already_present = False

    if consumer is None:
        consumer = ingest_stream_consumer_class(
            config=desired_config,
            ingest_transport=desired_transport,
            audio_buffer=desired_audio_buffer,
            coordinate_frame=desired_coordinate_frame,
        )
        state.ingest_stream_consumer = consumer
    if consumer.is_running:
        return True
    logger.warning(
        "Ingest stream consumer is %s; starting sidecar SSE consumer",
        "stopped" if consumer_already_present else "not initialized",
    )
    consumer.start()
    return True


async def launch_managed_ingest_sidecar(
    settings,
    *,
    logger,
    sidecar_state_class,
    start_ingest_sidecar: Callable[[object], Awaitable["asyncio.subprocess.Process | None"]],
    supervise_ingest_sidecar: Callable[[object, "asyncio.subprocess.Process", IngestSidecarRuntimeState], Awaitable[None]],
    startup_failure_log_message: str,
) -> tuple[IngestSidecarRuntimeState, asyncio.Task | None]:
    sidecar_state = sidecar_state_class()
    sidecar_supervision_task: asyncio.Task | None = None
    if should_autostart_ingest_sidecar(settings):
        try:
            sidecar_process = await start_ingest_sidecar(settings)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("%s: %s", startup_failure_log_message, exc)
            sidecar_state.status = "startup_failed"
        else:
            if sidecar_process is not None:
                sidecar_state._current_process = sidecar_process
                sidecar_state.status = "running"
                sidecar_state.pid = sidecar_process.pid
                sidecar_supervision_task = asyncio.create_task(
                    supervise_ingest_sidecar(settings, sidecar_process, sidecar_state)
                )
            else:
                sidecar_state.status = "binary_not_found"
    else:
        sidecar_state.status = "disabled"
    return sidecar_state, sidecar_supervision_task


async def shutdown_managed_ingest_sidecar(
    sidecar_state: IngestSidecarRuntimeState,
    sidecar_supervision_task: asyncio.Task | None,
    *,
    force_kill_on_timeout: bool,
    logger,
    shutdown_timeout_seconds: float,
) -> None:
    if sidecar_supervision_task is not None:
        sidecar_supervision_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
            await asyncio.wait_for(sidecar_supervision_task, timeout=shutdown_timeout_seconds)

    current_sidecar = sidecar_state._current_process
    if current_sidecar is None or current_sidecar.returncode is not None:
        return

    logger.info("Stopping ingest sidecar (pid %d)", current_sidecar.pid)
    # SIGTERM only the sidecar leader. It closes the classifier helper's stdin,
    # allowing the helper's `finally: classifier.close()` to release BirdNET's
    # multiprocessing semaphores and shared-memory blocks. Signaling the whole
    # group here skips that cleanup and leaves resource_tracker warnings.
    current_sidecar.terminate()
    if not force_kill_on_timeout:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(current_sidecar.wait(), timeout=shutdown_timeout_seconds)
        return

    try:
        await asyncio.wait_for(current_sidecar.wait(), timeout=shutdown_timeout_seconds)
    except asyncio.TimeoutError:
        logger.warning("Ingest sidecar did not exit cleanly; sending SIGKILL")
        _signal_ingest_sidecar_process_tree(current_sidecar, FORCE_KILL_SIGNAL, logger=logger)
        await current_sidecar.wait()


def _signal_ingest_sidecar_process_tree(process, sig: signal.Signals, *, logger) -> None:
    """Signal the managed sidecar and its classifier-worker descendants."""
    if os.name == "posix" and process.pid is not None:
        try:
            os.killpg(process.pid, sig)
            return
        except ProcessLookupError:
            return
        except OSError as exc:
            logger.warning(
                "Failed to signal ingest sidecar process group; signaling the leader only: %s",
                exc,
            )
    if sig == FORCE_KILL_SIGNAL:
        process.kill()
    else:
        process.terminate()


def fetch_ingest_sidecar_health(port: int, timeout_seconds: float = 0.5) -> dict[str, object] | None:
    request = urllib.request.Request(_sidecar_healthcheck_url(port), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            if getattr(response, "status", None) != 200:
                return None
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, TimeoutError, ValueError, urllib.error.HTTPError, urllib.error.URLError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def probe_ingest_sidecar_ready(port: int, timeout_seconds: float = 0.5) -> bool:
    payload = fetch_ingest_sidecar_health(port, timeout_seconds)
    return isinstance(payload, dict) and payload.get("status") == "ok"


# How long an unready sidecar gets to exit after SIGTERM before its process tree is SIGKILLed.
UNREADY_SIDECAR_TERMINATE_GRACE_SECONDS = 1.0


async def wait_for_ingest_sidecar_ready(
    process: "asyncio.subprocess.Process",
    *,
    port: int,
    timeout_seconds: float = 5.0,
    poll_interval_seconds: float = 0.1,
    probe_ready: Callable[[int], bool] | None = None,
) -> None:
    """Return once the child answers its healthcheck; otherwise stop it and raise.

    Every non-ready exit (timeout, early exit, probe error, or the lifespan being
    cancelled mid-wait) stops the child before propagating: the caller has no
    handle on it yet, so leaving it running would orphan a sidecar holding the port.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    if probe_ready is None:
        probe_ready = probe_ingest_sidecar_ready
    try:
        while True:
            if process.returncode is not None:
                if await asyncio.to_thread(probe_ready, port):
                    raise RuntimeError(
                        "Ingest sidecar child process exited, but readiness endpoint is already healthy on "
                        f"port {port}. Another ingest worker is likely already running."
                    )
                raise RuntimeError(
                    f"Ingest sidecar exited before readiness check completed (code {process.returncode})"
                )
            if await asyncio.to_thread(probe_ready, port):
                return
            if loop.time() >= deadline:
                raise RuntimeError(
                    f"Ingest sidecar did not become ready on port {port} within {timeout_seconds:.1f}s"
                )
            await asyncio.sleep(poll_interval_seconds)
    except BaseException:
        await _stop_unready_ingest_sidecar(process)
        raise


async def _stop_unready_ingest_sidecar(process: "asyncio.subprocess.Process") -> None:
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=UNREADY_SIDECAR_TERMINATE_GRACE_SECONDS)
    except asyncio.TimeoutError:
        # Startup may already have spawned the classifier helper tree (own session): kill all of it.
        _signal_ingest_sidecar_process_tree(process, FORCE_KILL_SIGNAL, logger=_runtime_logger)
        await process.wait()


async def start_ingest_sidecar(
    settings,
    *,
    default_classifier_command_json_builder: Callable[[object], str | None],
    probe_ready: Callable[..., bool],
    wait_for_ready: Callable[..., Awaitable[None]],
    create_subprocess_exec: Callable[..., Awaitable[asyncio.subprocess.Process]],
    logger,
    site_geometry_json_provider: Callable[[], Awaitable[str | None]] | None = None,
) -> "asyncio.subprocess.Process | None":
    """Launch the Rust ingest sidecar as a managed child process.

    ``site_geometry_json_provider`` is awaited on every (re)launch so a
    restarted sidecar starts from the latest adopted geometry, not the first.
    """
    process_config = ingest_sidecar_process_config(settings)
    sidecar_startup = ingest_sidecar_startup_config(settings)
    binary = process_config.binary_path
    if not binary.exists():
        logger.warning(
            "Ingest sidecar binary not found at %s; sidecar will not start. "
            "Build it with: scripts/build_rust.sh --sidecar",
            binary,
        )
        return None
    probe_ready_for_configured_timeout = functools.partial(
        probe_ready,
        timeout_seconds=sidecar_startup.healthcheck_timeout_seconds,
    )
    if await asyncio.to_thread(probe_ready_for_configured_timeout, process_config.sidecar_port):
        raise RuntimeError(
            "Ingest sidecar readiness endpoint is already healthy on "
            f"port {process_config.sidecar_port}. Another ingest worker is likely already running."
        )
    site_geometry_json = await site_geometry_json_provider() if site_geometry_json_provider is not None else None
    env = build_ingest_sidecar_environment(
        settings,
        default_classifier_command_json_builder=default_classifier_command_json_builder,
        site_geometry_json=site_geometry_json,
    )
    if process_config.allow_non_tmpfs_journal and platform.system() == "Linux":
        logger.warning(
            "Ingest sidecar journal tmpfs enforcement is DISABLED on Linux "
            "(ingest_sidecar_allow_non_tmpfs_journal=True). Raw audio frames may be "
            "written to physical disk instead of RAM. Set "
            "MINIMAPPR_SIDECAR_ALLOW_NON_TMPFS_JOURNAL=false and mount the journal "
            "root (%s/journal) on tmpfs/ramfs for production.",
            process_config.spool_dir,
        )
    logger.info(
        "Starting ingest sidecar: %s (port %d, storage %s, spool %s, journal budget %d, reserve %d, allow non-tmpfs %s)",
        binary,
        process_config.sidecar_port,
        process_config.storage_mode,
        process_config.spool_dir,
        process_config.total_journal_budget_bytes,
        process_config.admission_reserve_bytes,
        process_config.allow_non_tmpfs_journal,
    )
    subprocess_kwargs: dict[str, object] = {"env": env}
    if os.name == "posix":
        # The sidecar launches the classifier helper, which in turn launches
        # BirdNET multiprocessing workers. Give that entire tree a separate
        # session so an operator's Ctrl-C only interrupts this Uvicorn process;
        # lifespan shutdown can then stop the child tree deliberately.
        subprocess_kwargs["start_new_session"] = True
    process = await create_subprocess_exec(str(binary), **subprocess_kwargs)
    await wait_for_ready(
        process,
        port=process_config.sidecar_port,
        timeout_seconds=sidecar_startup.ready_timeout_seconds,
        poll_interval_seconds=sidecar_startup.ready_poll_interval_seconds,
        probe_ready=probe_ready_for_configured_timeout,
    )
    logger.info("Ingest sidecar ready on port %d", process_config.sidecar_port)
    return process


async def supervise_ingest_sidecar(
    settings,
    initial_process: "asyncio.subprocess.Process",
    state: IngestSidecarRuntimeState,
    *,
    start_ingest_sidecar: Callable[[object], Awaitable[asyncio.subprocess.Process | None]],
    logger,
) -> None:
    """Watch the ingest sidecar and restart it on unexpected exit."""
    process = initial_process
    state._current_process = process
    state.status = "running"
    state.pid = process.pid
    while True:
        returncode = await process.wait()
        state.last_exit_code = returncode
        if returncode in (0, -15):
            state.status = "stopped"
            state._current_process = None
            return
        state.restart_count += 1
        state.status = "restarting"
        logger.warning(
            "Ingest sidecar exited unexpectedly (code %d); restarting (attempt %d)",
            returncode,
            state.restart_count,
        )
        await asyncio.sleep(2.0)
        try:
            new_process = await start_ingest_sidecar(settings)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to restart ingest sidecar: %s", exc)
            state.status = "crashed"
            state._current_process = None
            return
        if new_process is None:
            state.status = "binary_not_found"
            state._current_process = None
            return
        process = new_process
        state._current_process = process
        state.status = "running"
        state.pid = process.pid
