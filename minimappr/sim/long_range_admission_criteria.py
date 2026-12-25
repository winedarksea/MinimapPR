"""The faint-call admission measurements behind the Wave 2 trigger criteria,
re-run for the long-range ladder gate with the same harnesses that produced
``docs/faint_call_admission_results.md`` (so "69 %", "77/h", "chips 6/8" and
"6 startup false triggers" stay comparable):

- **offline trigger noise replay** (``trigger_noise_replay``): the trigger
  decision over minutes of the quiet and rain backgrounds; steady false
  triggers per hour and false triggers in the first 30 s;
- **admission cells** (``tests/faint_admission_sweep.py run_admission_cell``):
  the sweep's call schedule (chips, syllables, sustained calls) streamed
  through the full app on one backend with the gate's environment; admitted
  fraction overall and for chips. It always uses the constant classifier
  (admission, not labels).

The admission cells live in the test tree with their fixture chain (scene
synthesis, streaming harness, ~3k lines), so this module imports them from
the repository checkout: the gate is a development benchmark run from a
checkout. Which relative trigger and short-block flags the offline replay
models follows the backend: Python direct reads the ``trigger_*`` keys; the
sidecar reads ``localization_trigger_noise_floor_relative_enabled`` /
``_relative_db`` and ``localization_trigger_short_block_*``. With
``localization_impulse_family_enabled`` the replay also models the impulse
family (its own cooldown, short-block sub-decision), on both backends.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from minimappr.config import Settings
from minimappr.core.impulse_detector_family import ImpulseFamilyParameters
from minimappr.core.ingest_relative_trigger import RelativeTriggerConfig
from minimappr.sim.long_range_ladder_config import AdmissionCriteriaRunConfig
from minimappr.sim.replay_app_environment import scoped_environment, without_persisted_config_overrides
from minimappr.sim.synthetic_noise_backgrounds import QUIET_BACKGROUND, RAIN_BACKGROUND, Background
from minimappr.sim.trigger_noise_replay import replay_python_trigger_on_noise
from minimappr.sim.use_case_replay_bridge import IngestBackend

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CHIP_CALL_KIND = "chip"
GATE_CANDIDATE_NAME_SUFFIX = "_gate"


def effective_settings_for(app_environment: Mapping[str, str]) -> Settings:
    """``Settings.from_env()`` with the gate's overrides applied on top of the process environment."""
    with scoped_environment(dict(app_environment)), without_persisted_config_overrides():
        return Settings.from_env()


def modelled_trigger_flags(backend: IngestBackend, settings: Settings) -> tuple[bool, bool]:
    """(relative trigger enabled, short-block excess enabled) of the backend's live trigger."""
    if backend is IngestBackend.RUST_SIDECAR:
        return (
            bool(settings.localization_trigger_noise_floor_relative_enabled),
            bool(settings.localization_trigger_short_block_excess_enabled),
        )
    return bool(settings.trigger_noise_floor_relative_enabled), bool(settings.trigger_short_block_excess_enabled)


def modelled_relative_trigger_parameters(backend: IngestBackend, settings: Settings) -> tuple[RelativeTriggerConfig, float]:
    """(relative trigger config, short-block seconds) of the backend's live
    trigger. The sidecar reads its own ``localization_trigger_*`` keys (SNR and
    short block); floor rise/fall/warm-up are not forwarded to it, so those
    stay the shared Settings values."""
    python_config = settings.relative_trigger_config()
    if backend is IngestBackend.RUST_SIDECAR:
        sidecar_config = dataclasses.replace(
            python_config,
            enabled=bool(settings.localization_trigger_noise_floor_relative_enabled),
            snr_db=float(settings.localization_trigger_noise_floor_relative_db),
            median_channel_level=bool(settings.localization_trigger_median_channel_level_enabled),
        )
        return sidecar_config, float(settings.localization_trigger_short_block_seconds)
    return python_config, float(settings.trigger_short_block_seconds)


def modelled_same_sound_check(backend: IngestBackend, settings: Settings) -> bool:
    """Whether the backend also requires the microphones to agree before it triggers."""
    if backend is IngestBackend.RUST_SIDECAR:
        return bool(settings.localization_trigger_cross_channel_similarity_enabled)
    return bool(settings.trigger_cross_channel_similarity_enabled)


def modelled_impulse_family(settings: Settings, short_block_seconds: float) -> ImpulseFamilyParameters | None:
    """The impulse family the replay models (None while the flag is off), at the backend's block length."""
    if not settings.localization_impulse_family_enabled:
        return None
    return dataclasses.replace(ImpulseFamilyParameters.from_settings(settings), short_block_seconds=short_block_seconds)


def offline_trigger_noise_metrics(backend: IngestBackend, settings: Settings, replay_seconds: float) -> dict[str, Any]:
    relative_enabled, short_block_enabled = modelled_trigger_flags(backend, settings)
    relative_trigger_config, short_block_seconds = modelled_relative_trigger_parameters(backend, settings)
    impulse_family = modelled_impulse_family(settings, short_block_seconds)
    metrics: dict[str, Any] = {
        "offline_noise_replay_seconds": replay_seconds,
        "offline_relative_trigger_modelled": relative_enabled,
        "offline_short_block_excess_modelled": short_block_enabled,
        "offline_impulse_family_modelled": impulse_family is not None,
        "offline_relative_trigger_snr_db_modelled": relative_trigger_config.snr_db,
        "offline_short_block_seconds_modelled": short_block_seconds,
        "offline_same_sound_check_modelled": modelled_same_sound_check(backend, settings),
    }
    for background in (QUIET_BACKGROUND, RAIN_BACKGROUND):
        replay = replay_python_trigger_on_noise(
            f"{backend.value}{GATE_CANDIDATE_NAME_SUFFIX}",
            background,
            settings,
            relative_enabled=relative_enabled,
            short_block_enabled=short_block_enabled,
            replay_seconds=replay_seconds,
            relative_trigger_config=relative_trigger_config,
            short_block_seconds=short_block_seconds,
            impulse_family=impulse_family,
            same_sound_check=modelled_same_sound_check(backend, settings),
        )
        metrics[f"offline_{background.name}_steady_false_triggers_per_hour"] = replay.steady_false_triggers_per_hour
        metrics[f"offline_{background.name}_steady_broadband_false_triggers_per_hour"] = (
            replay.steady_broadband_false_triggers_per_hour
        )
        metrics[f"offline_{background.name}_startup_false_triggers"] = replay.startup_false_triggers
        metrics[f"offline_{background.name}_startup_impulse_false_triggers"] = replay.startup_impulse_false_triggers
        metrics[f"offline_{background.name}_steady_impulse_false_triggers"] = replay.steady_impulse_false_triggers
        metrics[f"offline_{background.name}_trigger_microseconds_per_frame"] = replay.microseconds_per_frame
    return metrics


def _import_admission_harness():
    """The sweep harness from the checkout's test tree (namespace package ``tests``)."""
    if str(REPOSITORY_ROOT) not in sys.path:
        # A checkout-only benchmark: make the repository root importable for ``tests.*``.
        sys.path.insert(0, str(REPOSITORY_ROOT))
    from tests.faint_admission_sweep import AdmissionCandidate, run_admission_cell  # noqa: PLC0415

    return AdmissionCandidate, run_admission_cell


def _fraction(rows, predicate) -> float | None:
    rows = list(rows)
    return None if not rows else sum(1 for row in rows if predicate(row)) / len(rows)


def admission_cell_metrics(cell, prefix: str) -> dict[str, Any]:
    """Flat metrics of one ``AdmissionCellResult`` (the sweep's admitted / chips columns)."""
    chips = [row for row in cell.rows if row.kind == CHIP_CALL_KIND]
    return {
        f"{prefix}_calls": len(cell.rows),
        f"{prefix}_admitted_fraction": _fraction(cell.rows, lambda row: row.admitted),
        f"{prefix}_solved_fraction": _fraction(cell.rows, lambda row: row.solved),
        f"{prefix}_chip_count": len(chips),
        f"{prefix}_chip_admitted_count": sum(1 for row in chips if row.admitted),
        f"{prefix}_chip_admitted_fraction": _fraction(chips, lambda row: row.admitted),
        f"{prefix}_app_false_triggers": cell.false_triggers,
        f"{prefix}_app_false_triggers_per_hour": cell.false_triggers_per_hour,
        f"{prefix}_app_false_trigger_exposure_seconds": cell.false_trigger_exposure_seconds,
        f"{prefix}_all_uploads_received": all(row.received for row in cell.rows),
        f"{prefix}_wall_seconds": cell.wall_seconds,
    }


def admission_cell_backgrounds(config: AdmissionCriteriaRunConfig) -> tuple[Background, ...]:
    return (QUIET_BACKGROUND, RAIN_BACKGROUND) if config.include_rain_cell else (QUIET_BACKGROUND,)


def run_admission_cells(
    backend: IngestBackend,
    app_environment: Mapping[str, str],
    config: AdmissionCriteriaRunConfig,
    work_directory: Path,
) -> dict[str, Any]:
    """Admission cells for the gate's backend and environment; metrics prefixed ``admission_<background>``."""
    import pytest  # noqa: PLC0415 - the harness patches the environment through a MonkeyPatch

    admission_candidate, run_admission_cell = _import_admission_harness()
    candidate = admission_candidate(f"{backend.value}{GATE_CANDIDATE_NAME_SUFFIX}", backend.value, dict(app_environment))
    optional_arguments: dict[str, Any] = {}
    if config.snr_steps_db is not None:
        optional_arguments["snr_steps_db"] = config.snr_steps_db
    if config.noise_only_tail_seconds is not None:
        optional_arguments["noise_only_tail_seconds"] = config.noise_only_tail_seconds
    metrics: dict[str, Any] = {}
    for background in admission_cell_backgrounds(config):
        cell_directory = work_directory / f"admission_{backend.value}_{background.name}"
        cell_directory.mkdir(parents=True, exist_ok=True)
        with pytest.MonkeyPatch.context() as monkeypatch:
            cell = run_admission_cell(monkeypatch, cell_directory, candidate, background, **optional_arguments)
        metrics.update(admission_cell_metrics(cell, f"admission_{background.name}"))
    return metrics
